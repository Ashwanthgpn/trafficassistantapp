# Intelligent Junction Signal Manager 🚦

An AI-powered traffic management system that analyses vehicle density at a four-way intersection using YOLOv8 and generates dynamic traffic signal schedules based on vehicle counts, configurable priority weights, and manual urgency inputs.

The application is built using Python, Streamlit, OpenCV, and the Ultralytics YOLOv8 framework.

## Overview

Traditional traffic signals often operate on fixed-time cycles without considering real-time traffic conditions at individual junctions.

This project introduces an intelligent, image-based traffic signal management approach that evaluates traffic conditions across four directions — North, East, South, and West — and dynamically determines which direction should receive green-signal priority.

By combining computer vision-based vehicle detection with a weighted priority scoring mechanism, the system generates an adaptive signal sequence and allocates green-light durations according to the analysed traffic conditions.

## Key Features

### 1. AI-Based Vehicle Detection
- Uses the YOLOv8 object detection model to identify vehicles from uploaded traffic images.
- Detects and classifies:
  - Cars
  - Motorcycles
  - Buses
  - Trucks
- Displays bounding boxes, vehicle labels, and detection confidence scores.
- Generates annotated images for visual inspection.

### 2. Four-Direction Traffic Analysis
- Supports traffic analysis across four junction approaches:
  - North
  - East
  - South
  - West
- Accepts an individual traffic image for each direction.
- Calculates vehicle counts and traffic priority scores independently for each approach.

### 3. Weighted Traffic Priority Algorithm

The system calculates a priority score for each direction using detected vehicle counts and manually configured urgency.

**Priority Score Formula:**

`Priority = (Emergency Count × Emergency Weight) + (Two-Wheeler Count × Two-Wheeler Weight) + (Car Count × Car Weight) + (Manual Urgency × Manual Urgency Weight)`

The weights can be adjusted through the Streamlit sidebar.

The current implementation groups detected buses and trucks into an emergency/transport category to assign them a higher priority weight.

### 4. Dynamic Green Signal Allocation

Green-light duration is allocated proportionally according to each direction's priority score.

**Green Duration Formula:**

`Green Duration = Minimum Green Time + (Maximum Green Time − Minimum Green Time) × (Direction Priority / Total Junction Priority)`

This allows higher-priority directions to receive longer green-signal durations within the configured minimum and maximum limits.

### 5. Interactive Traffic Signal Management
- Displays a junction signal board with red, yellow, and green indicators.
- Identifies the currently active green direction and the upcoming direction.
- Supports two traffic handling modes:
  - **Manual Mode:** Allows the operator to move the green signal to the next direction.
  - **Automatic Mode:** Automatically switches signal directions using a countdown timer.
- Provides a reset option to restart the signal cycle.

### 6. Traffic Analytics Dashboard

Provides direction-wise traffic insights, including:

- Total number of detected vehicles.
- Car and two-wheeler counts.
- Emergency/transport vehicle counts.
- Individual priority scores.
- Recommended signal sequence.
- Allocated green-signal duration.
- Annotated vehicle detection images.

### 7. Operational Suggestions

Provides basic traffic management recommendations based on the analysed conditions, including:

- Emergency/transport priority handling.
- Heavy congestion indications.
- Shorter signal cycles under low-traffic conditions.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | YOLOv8 |
| Deep Learning Framework | Ultralytics |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| Data Processing | Pandas |
| Web Application | Streamlit |
| Model Weights | YOLOv8n |

## System Architecture

The application follows this processing workflow:

```text
Traffic Images (4 Directions)
            |
            v
     Image Preprocessing
            |
            v
       YOLOv8 Detection
            |
            v
     Vehicle Classification
            |
            v
    Direction-Wise Counting
            |
            v
   Weighted Priority Scoring
            |
            v
    Priority-Based Ranking
            |
            v
  Dynamic Green-Time Allocation
            |
            v
   Traffic Signal Management
            |
            v
       Analytics Dashboard
```

## Project Structure

```text
trafficassistantapp/
│
├── app.py                  # Main Streamlit application
├── yolov8n.pt              # YOLOv8 model weights
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignored files
│
├── images.jpg              # Supporting image resource
├── 20170125041518_ppc-0638-699x380.jpg
├── VMEDO-Ambulance.jpg
├── Sungam - Ukkadam bypass 2.jpg
│
└── Other traffic images    # Sample traffic image resources
```

## Getting Started

### Prerequisites

Make sure the following are installed:

- Python 3.9 or later
- pip (Python package manager)
- Git (optional, for cloning the repository)

### 1. Clone the Repository

```bash
git clone https://github.com/Ashwanthgpn/trafficassistantapp.git
```

### 2. Navigate to the Project Directory

```bash
cd trafficassistantapp
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, typically at:

`http://localhost:8501`

## How to Use

1. Launch the Streamlit application.
2. Configure the priority weights in the sidebar.
3. Set the minimum and maximum green-signal durations.
4. Upload one traffic image for each direction: North, East, South, and West.
5. Optionally configure manual urgency overrides for individual directions.
6. Click **Analyze Junction & Generate Signal Plan**.
7. View the detected vehicles and direction-wise traffic analytics.
8. Review the generated priority ranking and green-signal allocation.
9. Select Manual or Automatic traffic handling mode.
10. Monitor and manage the signal sequence through the interactive dashboard.

## Current Implementation Scope

- Traffic analysis is performed using uploaded static images.
- The system analyses four junction directions independently.
- Vehicle detection uses the YOLOv8n model.
- The emergency/transport category currently maps to bus and truck classes.
- Green-signal allocation is based on a weighted priority algorithm.
- Manual urgency values can influence the generated signal sequence.
- The application is a software prototype and does not directly control physical traffic lights.

## Future Enhancements

- Integration with live CCTV feeds for continuous traffic monitoring.
- Real-time vehicle tracking and traffic density estimation.
- Dedicated ambulance and emergency vehicle recognition.
- Automatic number plate recognition (ANPR).
- Integration with IoT-based traffic signal controllers.
- Historical traffic analysis and congestion prediction.
- Geographical traffic monitoring across multiple intersections.
- Advanced adaptive signal optimisation using machine learning.

## Disclaimer

This project is developed for educational and research purposes as an intelligent traffic management prototype.

The generated signal schedules are recommendations based on uploaded images and configurable priority parameters. They are not intended to replace certified traffic control systems or be deployed directly on public roads without appropriate validation, safety mechanisms, and regulatory approval.

## Author

**Ashwanth GPN**

GitHub: [@Ashwanthgpn](https://github.com/Ashwanthgpn)

---

*An AI-driven approach towards smarter and more adaptive urban traffic management.* 🚦
