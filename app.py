import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="AI Traffic Signal Orchestrator", page_icon="🚦", layout="wide")

st.markdown(
    """
    <style>
    .signal-light {
        width: 26px;
        height: 26px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
    }
    .signal-card {
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 10px 12px;
        margin-bottom: 10px;
        background: #0f172a;
    }
    .dir-label {
        color: #e2e8f0;
        font-weight: 600;
        margin-right: 10px;
    }
    .red { background: #ef4444; }
    .yellow { background: #f59e0b; }
    .green { background: #22c55e; }
    .blink {
        animation: glow 1s infinite;
        box-shadow: 0 0 12px #22c55e, 0 0 20px #22c55e;
    }
    .red-glow { box-shadow: 0 0 8px #ef4444; }
    .yellow-glow { box-shadow: 0 0 10px #f59e0b, 0 0 16px #f59e0b; }
    .green-glow { box-shadow: 0 0 12px #22c55e, 0 0 20px #22c55e; }
    @keyframes glow {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.35; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


MODEL = load_model()

# COCO class ids for this use-case.
CAR_CLASSES = {2}
TWO_WHEELER_CLASSES = {3}
EMERGENCY_TRANSPORT_CLASSES = {5, 7}  # bus, truck


def detect_vehicles_from_upload(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return None

    results = MODEL(img)
    total_cars = 0
    total_two_wheelers = 0
    total_emergency = 0

    annotated = img.copy()
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            if class_id not in CAR_CLASSES and class_id not in TWO_WHEELER_CLASSES and class_id not in EMERGENCY_TRANSPORT_CLASSES:
                continue

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if class_id in CAR_CLASSES:
                label, color = "car", (0, 255, 0)
                total_cars += 1
            elif class_id in TWO_WHEELER_CLASSES:
                label, color = "motorcycle", (255, 0, 0)
                total_two_wheelers += 1
            else:
                label, color = "emergency/transport", (0, 0, 255)
                total_emergency += 1

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"{label} {confidence:.2f}",
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return {
        "cars": total_cars,
        "two_wheelers": total_two_wheelers,
        "emergency": total_emergency,
        "total": total_cars + total_two_wheelers + total_emergency,
        "image": annotated_rgb,
    }


def compute_priority(direction_data, weights):
    return (
        direction_data["emergency"] * weights["emergency"]
        + direction_data["two_wheelers"] * weights["two_wheelers"]
        + direction_data["cars"] * weights["cars"]
        + direction_data["manual_urgency"] * weights["manual_urgency"]
    )


def signal_markup(color, blinking=False):
    blink_class = " blink" if blinking else ""
    return f"<span class='signal-light {color}{blink_class}'></span>"


def render_signal_board(ordered_dirs, cycle_index):
    active = ordered_dirs[cycle_index]
    next_dir = ordered_dirs[(cycle_index + 1) % len(ordered_dirs)]
    st.markdown("### Junction Signal Board")

    for direction in ordered_dirs:
        if direction == active:
            light = "<span class='signal-light green green-glow blink'></span>"
            state = "GREEN (active)"
        elif direction == next_dir:
            light = "<span class='signal-light yellow yellow-glow blink'></span>"
            state = "YELLOW (next)"
        else:
            light = "<span class='signal-light red red-glow'></span>"
            state = "RED (wait)"

        st.markdown(
            f"<div class='signal-card'><span class='dir-label'>{direction}</span>{light}<span style='color:#cbd5e1'>{state}</span></div>",
            unsafe_allow_html=True,
        )


st.title("🚦 Intelligent Junction Signal Manager")
st.caption(
    "Upload one image per direction, analyze traffic density, and generate a dynamic green-signal plan with emergency-first priority."
)

with st.sidebar:
    st.subheader("Priority Configuration")
    emergency_weight = st.slider("Emergency weight", 5, 20, 12)
    two_wheeler_weight = st.slider("Two-wheeler weight", 1, 10, 4)
    car_weight = st.slider("Car weight", 1, 10, 3)
    manual_urgency_weight = st.slider("Manual urgency weight", 1, 10, 2)
    min_green_sec = st.slider("Minimum green duration (sec)", 5, 30, 12)
    max_green_sec = st.slider("Maximum green duration (sec)", 20, 120, 50)

weights = {
    "emergency": emergency_weight,
    "two_wheelers": two_wheeler_weight,
    "cars": car_weight,
    "manual_urgency": manual_urgency_weight,
}

directions = ["North", "East", "South", "West"]
st.markdown("### Upload Junction Images")
st.write("Provide latest frame from each direction camera.")

upload_cols = st.columns(4)
uploads = {}
manual_urgency = {}
for idx, direction in enumerate(directions):
    with upload_cols[idx]:
        uploads[direction] = st.file_uploader(
            f"{direction} direction",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"uploader_{direction}",
        )
        manual_urgency[direction] = st.slider(
            f"{direction} urgency override",
            min_value=0,
            max_value=10,
            value=0,
            help="Use this if traffic police reports temporary congestion/incident.",
            key=f"urgency_{direction}",
        )

analyze_clicked = st.button("Analyze Junction & Generate Signal Plan", type="primary", use_container_width=True)

if "cycle_index" not in st.session_state:
    st.session_state.cycle_index = 0
if "traffic_mode" not in st.session_state:
    st.session_state.traffic_mode = "Manual"
if "remaining_sec" not in st.session_state:
    st.session_state.remaining_sec = 0
if "last_tick" not in st.session_state:
    st.session_state.last_tick = time.time()

if analyze_clicked:
    missing = [direction for direction in directions if uploads[direction] is None]
    if missing:
        st.error(f"Please upload images for all directions. Missing: {', '.join(missing)}")
    else:
        with st.spinner("Analyzing traffic images with YOLO..."):
            results = {}
            for direction in directions:
                detection = detect_vehicles_from_upload(uploads[direction])
                if detection is None:
                    st.error(f"Unable to read uploaded image for {direction}.")
                    st.stop()
                detection["manual_urgency"] = manual_urgency[direction]
                detection["priority_score"] = compute_priority(detection, weights)
                results[direction] = detection

        ranking = sorted(results.items(), key=lambda x: x[1]["priority_score"], reverse=True)
        ordered_directions = [x[0] for x in ranking]
        st.session_state.cycle_index = 0
        st.session_state.last_tick = time.time()

        total_priority = sum(v["priority_score"] for v in results.values()) or 1
        for direction, data in results.items():
            ratio = data["priority_score"] / total_priority
            duration = int(min_green_sec + (max_green_sec - min_green_sec) * ratio)
            data["green_duration"] = duration

        st.markdown("### Live Decision Panel")
        current = ordered_directions[st.session_state.cycle_index]
        next_idx = (st.session_state.cycle_index + 1) % len(ordered_directions)
        upcoming = ordered_directions[next_idx]

        status_col1, status_col2 = st.columns(2)
        with status_col1:
            st.markdown(
                f"{signal_markup('green', True)} **Current GREEN:** {current}  \n"
                f"Estimated duration: **{results[current]['green_duration']} sec**",
                unsafe_allow_html=True,
            )
        with status_col2:
            st.markdown(
                f"{signal_markup('yellow')} **Next in queue:** {upcoming}",
                unsafe_allow_html=True,
            )

        if results[current]["emergency"] > 0:
            st.warning(
                f"Emergency/transport vehicles detected in {current}. "
                "Priority was increased for faster clearance."
            )

        kpi_cols = st.columns(4)
        kpi_cols[0].metric("Total Vehicles", sum(v["total"] for v in results.values()))
        kpi_cols[1].metric("Total Two-Wheelers", sum(v["two_wheelers"] for v in results.values()))
        kpi_cols[2].metric("Emergency/Transport", sum(v["emergency"] for v in results.values()))
        kpi_cols[3].metric("Top Priority", current)

        st.markdown("### Direction-Wise Analytics")
        card_cols = st.columns(2)
        for i, direction in enumerate(directions):
            target_col = card_cols[i % 2]
            with target_col:
                st.subheader(f"{direction} Approach")
                st.image(results[direction]["image"], use_container_width=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Cars", results[direction]["cars"])
                m2.metric("2W", results[direction]["two_wheelers"])
                m3.metric("Emergency", results[direction]["emergency"])
                m4.metric("Score", round(results[direction]["priority_score"], 1))

        st.markdown("### Signal Sequence (Current Cycle)")
        plan_df = pd.DataFrame(
            [
                {
                    "Rank": idx + 1,
                    "Direction": direction,
                    "Priority Score": round(results[direction]["priority_score"], 2),
                    "Green Duration (sec)": results[direction]["green_duration"],
                    "Emergency Count": results[direction]["emergency"],
                }
                for idx, direction in enumerate(ordered_directions)
            ]
        )
        st.dataframe(plan_df, use_container_width=True, hide_index=True)

        st.markdown("### Operational Suggestions")
        if sum(v["emergency"] for v in results.values()) > 0:
            st.info("Emergency-first mode active: keep yellow transition short and clear lane blockages quickly.")
        if max(v["total"] for v in results.values()) > 20:
            st.info("Heavy congestion detected: consider extending maximum green time for top 2 directions.")
        if all(v["total"] < 5 for v in results.values()):
            st.info("Low traffic scenario: run shorter cycle to reduce waiting time at all approaches.")

        st.session_state.results = results
        st.session_state.ordered_directions = ordered_directions
        first_dir = ordered_directions[0]
        st.session_state.remaining_sec = int(results[first_dir]["green_duration"])

if "results" in st.session_state and "ordered_directions" in st.session_state:
    st.markdown("### Interactive Signal Control")
    st.radio(
        "Traffic Handling Mode",
        options=["Manual", "Automatic"],
        horizontal=True,
        key="traffic_mode",
        help="Manual: operator moves signal. Automatic: countdown runs and signal switches automatically.",
    )

    ordered = st.session_state.ordered_directions
    results = st.session_state.results

    if st.session_state.traffic_mode == "Automatic":
        now = time.time()
        elapsed_sec = int(now - st.session_state.last_tick)
        if elapsed_sec >= 1:
            st.session_state.remaining_sec = max(0, st.session_state.remaining_sec - elapsed_sec)
            st.session_state.last_tick = now

        while st.session_state.remaining_sec <= 0:
            st.session_state.cycle_index = (st.session_state.cycle_index + 1) % len(ordered)
            active_dir = ordered[st.session_state.cycle_index]
            st.session_state.remaining_sec += int(results[active_dir]["green_duration"])

    control_col1, control_col2 = st.columns([2, 1])
    with control_col1:
        if st.button("Move Green Signal to Next Direction", use_container_width=True, disabled=st.session_state.traffic_mode == "Automatic"):
            st.session_state.cycle_index = (st.session_state.cycle_index + 1) % len(ordered)
            active_dir = ordered[st.session_state.cycle_index]
            st.session_state.remaining_sec = int(results[active_dir]["green_duration"])
            st.session_state.last_tick = time.time()
            st.rerun()
    with control_col2:
        if st.button("Reset Cycle", use_container_width=True):
            st.session_state.cycle_index = 0
            first_dir = ordered[0]
            st.session_state.remaining_sec = int(results[first_dir]["green_duration"])
            st.session_state.last_tick = time.time()
            st.rerun()

    idx = st.session_state.cycle_index
    active = ordered[idx]
    next_dir = ordered[(idx + 1) % len(ordered)]
    render_signal_board(ordered, idx)
    if st.session_state.traffic_mode == "Automatic":
        countdown_cols = st.columns(3)
        countdown_cols[0].metric("Current Direction", active)
        countdown_cols[1].metric("Next Direction", next_dir)
        countdown_cols[2].metric("Live Countdown (sec)", int(st.session_state.remaining_sec))
    else:
        direction_cols = st.columns(2)
        direction_cols[0].metric("Current Direction", active)
        direction_cols[1].metric("Next Direction", next_dir)
    st.success(
        f"{st.session_state.traffic_mode} mode: Green is active for {active}. "
        f"Prepare {next_dir} next."
    )

    if st.session_state.traffic_mode == "Automatic":
        time.sleep(1)
        st.rerun()
