# Multi-Object Tracking with Classification and State Estimation
<p style="line-height:1.5; text-align: justify;">
This project implements a ROS 2 based multi-object tracking system that fuses LiDAR and camera data to detect, classify, localize, and track obstacles around an autonomous vehicle. LiDAR provides geometric information through clustered point measurements, while a DetectNet-based camera detector supplies semantic class labels. A Kalman-filter tracking layer combines these measurements over time to output stable object tracks with IDs and a simple static/dynamic state estimate. The system is designed to be fully modular, so sensing, tracking, and visualization components can be reused or replaced independently.

This repository contains two approaches that differ in which coordinate frame is used for the tracking process of the clustered LiDAR data, which are <b><i>tracking_car_frame</i></b> and <b><i>tracking_map_frame</i></b>.
</p>

## System Overview

<div align= "center">
    <img src="/images/block_diagrame.png" alt="alt text" title="Title" width="850">
</div>

#### Input
<p style="line-height:1.5; text-align: justify;">
  <ul>
    <li><b>2D LiDAR</b> provides range scans around the vehicle, later used for <i>LiDAR Region of Interest (ROI) setup</i> and clustering.</li>
    <li><b>Camera</b> streams RGB images for the <b>DetectNet</b> object detector that outputs 2D bounding boxes and class scores.</li>
    <li><b>OptiTrack System</b> supplies accurate local coordinates (position, orientation) which are then precised in <b>Ego Localization Kalman Filter</b> with a dedicated state vector <code>[x, y, yaw, vx, vy, yaw_rate]</code> in the <i>map_frame</i>.</li>
    <li>All sensors are linked together where static and dynamic transforms between <code>map</code>, <code>base_link</code>, <code>laser_frame</code>, and <code>camera_frames</code> are listened using <i>TF2ROS</i> so that both car-frame and map-frame tracking pipelines see consistent geometry.</li>
  </ul>
</p>

#### Perception
<p style="line-height:1.5; text-align: justify;">
<ul>
<li><b>LaserSCAN Clustering</b> converts LiDAR scans from polar to Cartesian, applies a configurable <i>LiDAR Region of Interest(ROI)</i> in front of the vehicle, and groups points into obstacles using the <i>DBSCAN clustering algorithm</i>.</li>
<li>Each cluster is summarized by centroid and edge points, either kept in the <code>car_frame</code> or transformed to the <code>map_frame</code> using TF2 and ego pose.</li>
<li><b>DetectNet</b> runs on camera images and provides <i>2D bounding boxes</i> and <i>class probabilities</i> and these classed are remapped as per object classes used by the tracker.</li>
<li>For sensor fusion, cluster centroids from LiDAR are transformed with <i>TF2ROS</i> and projected into the <code>camera frame/image plane</code>, so that each cluster can be associated with a DetectNet bounding box for semantic classification.</li>
<li><b>Ego Localization</b> fuses OptiTrack poses in a dedicated <i>Kalman Filter</i> to produce a smooth ego state in <code>map_frame</code>, which is used to transform LiDAR clusters into the map frame for the <b><i>tracking_in_map_frame</i></b> pipeline and provide reference ground truth for the <b><i>tracking_in_car_frame</i></b> pipeline.</li>
</ul>
</p>

#### Tracking Process
<p style="line-height:1.5; text-align: justify;">
  <ul>
    <li>The tracker consumes LiDAR clusters (in either <b><i>car_frame</i></b> or <b><i>map_frame</i></b>), associated camera detections, and the ego state.</li>
    <li>A <i>GNN tracking algorithm with Mahalanobis gating</i> performs <b>Data Association</b>, matching current measurements to existing tracks based on predicted covariance and spatial proximity.</li>
    <li><b>Track Maintenance</b> handles track creation, confirmation, and deletion, keeping only active objects and enforcing a limited track budget.</li>
    <li>A second <b>Kalman Filter</b> with an object state vector <code>[x, y, z, vx, vy, vz]</code> which is in <code>car or map frame</code> runs prediction and update for each track, producing <b>Tracks in current frame</b> with smoothed positions and velocities.</li>
    <li><b>Classification</b> attaches or refines a semantic class per track by combining LiDAR geometry with <b>DetectNet</b> associations by projecting the LiDAR points inside bounding boxes.</li>
    <li><b>State Estimation</b> interprets track velocities in the <code>tracking_car_frame</code> pipeline, it uses <code>/ego_odom</code> to reason about motion relative to the ego vehicle and in the <code>tracking_map_frame</code> pipeline, it works directly on world-referenced velocities (already transformed to <code>map_code</code>) and does not require <code>/ego_odom</code> again, allowing clean separation between static and dynamic obstacles.</li>
  </ul>
</p>


#### Data Visualization
<p style="line-height:1.5; text-align: justify;">
  <ul>
    <li>This block makes use of the information published on the <code>/tracks</code> topic, where each obstacle is described by its position, velocity, class label, and static/dynamic state which can available in <code>car_frame</code> and <code>map_frame</code> as per the tracking process.</li>
    <li><b>PlotJuggler</b> subscribes to <code>/tracks</code> to display time series of positions and velocities, which helps to quickly verify the reduction in noise better raw and estimated data.</li>
    <li><b>Image Overlay</b> node combines the camera image with the same track data and draws bounding boxes, track IDs, motion state, and class names directly on the image.</li>
    <li><b>ModelCity Map Viewer</b> uses <code>/ego_odom</code> and <code>/tracks</code> to place the ego vehicle and all obstacles on a top-down map of ModelCity, giving an intuitive view of where static and dynamic objects are located in the environment.</li>
  </ul>
</p>

## Test Scenarios

<b>Scenario 1 – Ego car static, obstacles static</b>  
Vehicle and obstacles are all stationary. This scenario checks the transform chain and Kalman filter under ideal conditions: LiDAR clusters and camera detections stay fixed, visualize reduction in noise, and all objects are correctly classified as static.

<b>Scenario 2 – Ego car static, obstacles dynamic</b>  
The ego vehicle is parked while obstacles move through the scene. This isolates object motion and is used to verify that the tracker follows moving targets with stable IDs, gives non-zero velocities only to dynamic objects, and keeps background structures classified as static.

<b>Scenario 3 – Ego car dynamic, obstacles static and dynamic</b>  
Both the vehicle and obstacles move, with some objects fixed in the environment and others moving. This realistic scenario tests whether ego motion (from odometry/TF) is handled correctly so that static objects stay fixed in the map frame, dynamic objects show meaningful trajectories, and the full LiDAR–camera tracking and state estimation pipeline behaves reliably.

## Results
- [Tracking in car frame](tracking_car_frame/README.md)
- [Tracking in map frame](tracking_map_frame/README.md)

