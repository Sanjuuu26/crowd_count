from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3, os, json, threading, time, random
from werkzeug.security import generate_password_hash, check_password_hash
from create_db import DB_NAME, init_db, get_db
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from shapely.geometry import box, Point

# ---------------- Initialize DB ----------------
init_db()

# ---------------- Flask App ----------------
app = Flask(__name__)
app.secret_key = "your_secret_key_2024"
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- Models ----------------
yolo_model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

# ---------------- Shared Data ----------------
zone_counts = {}
population_history = []
activity_points = []
zone_boxes = {}
lock = threading.Lock()
processing_thread = None
stop_processing = False
show_tracking_ids = False
persons_data = []

# ---------------- Alert System ----------------
alert_config = {
    "crowd_threshold": 20,
    "dwell_time_threshold": 300,
    "restricted_zone_alerts": True,
    "email_notifications": False
}

person_dwell_times = {}
active_alerts = []

# ---------------- Video Processing ----------------
def process_video(video_source):
    global zone_counts, population_history, activity_points, stop_processing, show_tracking_ids, persons_data, person_dwell_times, active_alerts
    
    cap = cv2.VideoCapture(video_source)
    frame_count = 0
    
    while not stop_processing:
        ret, frame = cap.read()
        if not ret:
            if video_source != 0:
                cap.release()
                cap = cv2.VideoCapture(video_source)
                continue
            break

        # YOLO prediction
        results = yolo_model.predict(frame, classes=[0])
        detections = [
            ([int(box[0]), int(box[1]), int(box[2]-box[0]), int(box[3]-box[1])], 1.0, "person")
            for r in results for box in r.boxes.xyxy.cpu().numpy()
        ]

        # Update DeepSort
        tracks = tracker.update_tracks(detections, frame=frame)
        counts = {z: 0 for z in zone_boxes.keys()}
        new_points = []
        current_persons = []
        current_time = time.time()

        for trk in tracks:
            if not trk.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, trk.to_ltrb())
            track_id = trk.track_id
            center_x, center_y = (x1 + x2)//2, (y1 + y2)//2
            
            # Demographics estimation
            height = y2 - y1
            if height < 100:
                age_group = "child"
            elif height < 160:
                age_group = "young"
            else:
                age_group = "adult"
                
            movement_speed = random.choice(["stationary", "slow", "normal", "fast"])
            
            person_data = {
                "id": track_id, 
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "age_group": age_group,
                "movement_speed": movement_speed,
                "zone": None
            }

            # Zone detection and dwell time tracking
            for label, (zx1, zy1, zx2, zy2) in zone_boxes.items():
                if zx1 <= center_x <= zx2 and zy1 <= center_y <= zy2:
                    counts[label] += 1
                    person_data["zone"] = label
                    
                    # Dwell time tracking
                    dwell_key = f"{track_id}_{label}"
                    if dwell_key not in person_dwell_times:
                        person_dwell_times[dwell_key] = {
                            "enter_time": current_time,
                            "zone": label
                        }
                    else:
                        # Check for dwell time alert
                        dwell_time = current_time - person_dwell_times[dwell_key]["enter_time"]
                        if dwell_time > alert_config["dwell_time_threshold"]:
                            alert_msg = f"Person {track_id} in zone '{label}' for {int(dwell_time/60)} minutes"
                            if not any(a["message"] == alert_msg for a in active_alerts):
                                active_alerts.append({
                                    "type": "dwell_time",
                                    "message": alert_msg,
                                    "severity": "warning",
                                    "timestamp": current_time
                                })
                    
                    new_points.append({
                        "x": center_x, 
                        "y": center_y, 
                        "activity": random.randint(5,12),
                        "age_group": age_group,
                        "movement": movement_speed
                    })

            current_persons.append(person_data)

        # Clean up old dwell time records
        for dwell_key in list(person_dwell_times.keys()):
            if current_time - person_dwell_times[dwell_key]["enter_time"] > 3600:
                del person_dwell_times[dwell_key]

        # Crowd density alert
        total_people = sum(counts.values())
        if total_people > alert_config["crowd_threshold"]:
            alert_msg = f"High crowd density: {total_people} people detected"
            if not any(a["message"] == alert_msg for a in active_alerts):
                active_alerts.append({
                    "type": "crowd",
                    "message": alert_msg,
                    "severity": "danger",
                    "timestamp": current_time
                })

        # Keep only recent alerts
        active_alerts = [a for a in active_alerts if current_time - a["timestamp"] < 300]

        with lock:
            zone_counts.update(counts)
            population_history.append(total_people)
            if len(population_history) > 50:
                population_history.pop(0)
            activity_points.extend(new_points)
            if len(activity_points) > 50:
                activity_points = activity_points[-50:]
            persons_data = current_persons

        time.sleep(0.1)
        frame_count += 1
    cap.release()

# ---------------- Routes ----------------
@app.route("/")
def home():
    return redirect(url_for("login"))

# ----------- Authentication -----------
@app.route("/login", methods=["GET","POST"])
def login():
    if request.method=="POST":
        email = request.form["email"]
        password = request.form["password"]
        with sqlite3.connect(DB_NAME) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE email=?", (email,))
            user = cursor.fetchone()
            if user and check_password_hash(user["password"], password):
                session["user_id"] = user["id"]
                session["name"] = user["name"]
                return redirect(url_for("dashboard"))
            else:
                flash("Invalid credentials","danger")
    return render_template("login.html")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method=="POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        hashed_pw = generate_password_hash(password)
        try:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO users (name,email,password) VALUES (?,?,?)",
                               (name,email,hashed_pw))
                conn.commit()
            flash("Registration successful! Please login.","success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already exists","danger")
    return render_template("register.html")

@app.route("/logout")
def logout():
    global stop_processing
    stop_processing = True
    session.clear()
    return redirect(url_for("login"))

# ----------- Dashboard -----------
@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html")

# ----------- Camera Management -----------
@app.route("/cameras")
def cameras():
    if "user_id" not in session:
        return redirect(url_for("login"))
    
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM cameras WHERE user_id=?", (session["user_id"],))
    user_cameras = cursor.fetchall()
    conn.close()
    
    return render_template("cameras.html", cameras=user_cameras)

@app.route("/add_camera", methods=["POST"])
def add_camera():
    if "user_id" not in session:
        return jsonify({"success": False, "error": "Not logged in"})
    
    name = request.form.get("name")
    source_type = request.form.get("source_type")
    source_value = request.form.get("source_value")
    
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO cameras (user_id, name, source_type, source_value) VALUES (?, ?, ?, ?)",
            (session["user_id"], name, source_type, source_value)
        )
        conn.commit()
        conn.close()
        flash("Camera added successfully!", "success")
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/start_camera_management/<int:camera_id>")
def start_camera_management(camera_id):
    global processing_thread, stop_processing
    
    if "user_id" not in session:
        return jsonify({"success": False, "error": "Not logged in"})
    
    # Stop current processing
    stop_processing = True
    if processing_thread:
        processing_thread.join()
    
    # Get camera details
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM cameras WHERE id=? AND user_id=?", (camera_id, session["user_id"]))
    camera = cursor.fetchone()
    
    if not camera:
        conn.close()
        return jsonify({"success": False, "error": "Camera not found"})
    
    # Update camera status to running
    cursor.execute("UPDATE cameras SET status='running' WHERE id=?", (camera_id,))
    conn.commit()
    conn.close()
    
    # Start processing with new camera
    stop_processing = False
    video_source = 0 if camera["source_type"] == "webcam" else camera["source_value"]
    
    processing_thread = threading.Thread(target=process_video, args=(video_source,), daemon=True)
    processing_thread.start()
    
    # Update session
    session["current_camera_id"] = camera_id
    session["current_camera_name"] = camera["name"]
    session["use_camera"] = True
    session.pop("video_file", None)
    
    return jsonify({"success": True, "camera_name": camera["name"], "status": "running"})

@app.route("/stop_camera")
def stop_camera():
    global processing_thread, stop_processing
    
    if "user_id" not in session:
        return jsonify({"success": False})
    
    # Stop processing
    stop_processing = True
    if processing_thread:
        processing_thread.join()
    
    # Update camera status to stopped
    current_camera_id = session.get("current_camera_id")
    if current_camera_id:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("UPDATE cameras SET status='stopped' WHERE id=?", (current_camera_id,))
        conn.commit()
        conn.close()
    
    # Clear session
    session.pop("current_camera_id", None)
    session.pop("current_camera_name", None)
    session.pop("use_camera", None)
    
    return jsonify({"success": True, "status": "stopped"})

@app.route("/camera_status")
def camera_status():
    if "user_id" not in session:
        return jsonify({"status": "stopped"})
    
    current_camera_id = session.get("current_camera_id")
    if current_camera_id:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT status FROM cameras WHERE id=?", (current_camera_id,))
        camera = cursor.fetchone()
        conn.close()
        
        if camera:
            return jsonify({
                "status": camera["status"],
                "camera_id": current_camera_id,
                "camera_name": session.get("current_camera_name")
            })
    
    return jsonify({"status": "stopped"})

# ----------- Alert System -----------
@app.route("/alerts/settings", methods=["GET", "POST"])
def alert_settings():
    if "user_id" not in session:
        return redirect(url_for("login"))
    
    if request.method == "POST":
        alert_config.update({
            "crowd_threshold": int(request.form.get("crowd_threshold", 20)),
            "dwell_time_threshold": int(request.form.get("dwell_time_threshold", 300)),
            "restricted_zone_alerts": request.form.get("restricted_zone_alerts") == "on",
            "email_notifications": request.form.get("email_notifications") == "on"
        })
        flash("Alert settings updated!", "success")
    
    return render_template("alert_settings.html", config=alert_config)

@app.route("/api/alerts")
def api_alerts():
    if "user_id" not in session:
        return jsonify({"alerts": []})
    
    with lock:
        return jsonify({"alerts": active_alerts[-10:]})

# ----------- Zones Management -----------
@app.route("/zones", methods=["GET","POST"])
def zones():
    global zone_boxes, zone_counts
    if "user_id" not in session:
        return redirect(url_for("login"))
    conn = get_db()
    cursor = conn.cursor()
    if request.method=="POST":
        zones_data = request.form.get("zonesData")
        if zones_data:
            try:
                zones_json = json.loads(zones_data)
                zone_boxes = {}
                cursor.execute("DELETE FROM zones WHERE user_id=?", (session["user_id"],))
                for z in zones_json:
                    cursor.execute(
                        "INSERT INTO zones (user_id,label,x1,y1,x2,y2) VALUES (?,?,?,?,?,?)",
                        (session["user_id"], z["label"], z["x"], z["y"], z["x"]+z["w"], z["y"]+z["h"])
                    )
                    zone_boxes[z["label"]] = (z["x"], z["y"], z["x"]+z["w"], z["y"]+z["h"])
                    if z["label"] not in zone_counts:
                        zone_counts[z["label"]] = 0
                conn.commit()
            except Exception as e:
                print("Error saving zones:", e)
    cursor.execute("SELECT id,label,x1,y1,x2,y2 FROM zones WHERE user_id=?", (session["user_id"],))
    zones = cursor.fetchall()
    conn.close()
    video_file = session.get("video_file")
    use_camera = session.get("use_camera", False)
    return render_template("zones.html", zones=zones, video_file=video_file, use_camera=use_camera)

@app.route("/toggle_tracking")
def toggle_tracking():
    global show_tracking_ids
    value = request.args.get("id", "0")
    show_tracking_ids = value=="1"
    return "OK"

# ----------- Live Dashboard & API -----------
@app.route("/live_dashboard")
def live_dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("live_dashboard.html")

@app.route("/api/zone_data")
def api_zone_data():
    if "user_id" not in session:
        return jsonify({"zones": [], "population": [], "peak": 0, "heatmap": [], "total": 0, "active_zones": 0})
    with lock:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT label FROM zones WHERE user_id=?", (session["user_id"],))
        user_zones = [row["label"] for row in cursor.fetchall()]
        conn.close()

        zones_list = [{"label": l, "count": zone_counts.get(l,0)} for l in user_zones]
        total_population = sum(zone_counts.values())
        active_zones_count = sum(1 for v in zone_counts.values() if v>0)
        heatmap_points = activity_points[-20:] if activity_points else []
        pop_hist = [{"time": idx, "total": val} for idx, val in enumerate(population_history[-15:])] if population_history else []

        return jsonify({
            "zones": zones_list,
            "population": pop_hist,
            "peak": max(population_history) if population_history else 0,
            "heatmap": heatmap_points,
            "total": total_population,
            "active_zones": active_zones_count
        })

@app.route("/api/tracking_data")
def api_tracking_data():
    with lock:
        if show_tracking_ids:
            return jsonify({"persons": persons_data})
        else:
            return jsonify({"persons": []})

# ----------- Video Upload & Camera -----------
@app.route("/upload", methods=["POST"])
def upload():
    global processing_thread, stop_processing
    stop_processing = True
    if processing_thread: processing_thread.join()
    if "video" not in request.files:
        flash("No file selected!","danger")
        return redirect(url_for("dashboard"))
    file = request.files["video"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)
    session["video_file"] = file.filename
    session["use_camera"] = False
    stop_processing = False
    processing_thread = threading.Thread(target=process_video,args=(filepath,), daemon=True)
    processing_thread.start()
    return redirect(url_for("zones"))

@app.route("/start_camera")
def start_camera():
    global processing_thread, stop_processing
    stop_processing = True
    if processing_thread: 
        processing_thread.join()
    
    session.pop("video_file", None)
    session["use_camera"] = True
    
    # Update default camera status if it exists in database
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM cameras WHERE user_id=? AND source_type='webcam' LIMIT 1", (session["user_id"],))
    webcam = cursor.fetchone()
    
    if webcam:
        cursor.execute("UPDATE cameras SET status='running' WHERE id=?", (webcam["id"],))
        session["current_camera_id"] = webcam["id"]
        session["current_camera_name"] = "Default Webcam"
    conn.commit()
    conn.close()
    
    stop_processing = False
    processing_thread = threading.Thread(target=process_video, args=(0,), daemon=True)
    processing_thread.start()
    
    return redirect(url_for("zones"))

# ---------------- Run ----------------
if __name__=="__main__":
    app.run(debug=True)