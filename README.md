# Multi-Object Tracking with Classification and State Estimation
<p style="line-height:1.5; text-align: justify;">
This project implements a ROS 2 based multi-object tracking system that fuses LiDAR and camera data to detect, classify, localize, and track obstacles around an autonomous vehicle. LiDAR provides geometric information through clustered point measurements, while a DetectNet-based camera detector supplies semantic class labels. A Kalman-filter tracking layer combines these measurements over time to output stable object tracks with IDs and a simple static/dynamic state estimate. The system is designed to be fully modular, so sensing, tracking, and visualization components can be reused or replaced independently.

This repository contains two approaches that differ in which coordinate frame is used for the tracking process of the clustered LiDAR data, which are <b><i>tracking_car_frame</i></b> and <b><i>tracking_map_frame</i></b>.
</p>

## System Overview

<div align= "center">
    <img src="/resources/block_diagram.png" alt="alt text" title="Title" width="850">
</div>

[System Description](resources/system_description.md)

## Test Scenarios

<b>Scenario 1 – Ego car static, obstacles static</b>  
Vehicle and obstacles are all stationary. This scenario checks the transform chain and Kalman filter under ideal conditions: LiDAR clusters and camera detections stay fixed, visualize reduction in noise, and all objects are correctly classified as static.

<b>Scenario 2 – Ego car static, obstacles dynamic</b>  
The ego vehicle is parked while obstacles move through the scene. This isolates object motion and is used to verify that the tracker follows moving targets with stable IDs, gives non-zero velocities only to dynamic objects, and keeps background structures classified as static.

<b>Scenario 3 – Ego car dynamic, obstacles static and dynamic</b>  
Both the vehicle and obstacles move, with some objects fixed in the environment and others moving. This realistic scenario tests whether ego motion (from odometry/TF) is handled correctly so that static objects stay fixed in the map frame, dynamic objects show meaningful trajectories, and the full LiDAR–camera tracking and state estimation pipeline behaves reliably.

## Pipelines and Results

### Tracking Process in Map Frame

In this pipeline, LiDAR clusters are first transformed into the global map frame(`map`) using TF tree. The tracking process then operates directly in the map frame. Each track’s position and velocity are expressed in global coordinates, which makes it possible to distinguish truly static objects (fixed in the map) from moving ones and to analyze trajectories over longer time horizons. This is the final, world-referenced version of the system.

### Test Results

#### Scenario 1: Static Obstacles Noise Reduction
<p align='center'>
    <img src="/resources/results_map_frame/obstacles_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 2: Ego Vehicle Stationary
<p align='center'>
    <img src="/resources/results_map_frame/ego_vehicle_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 3: Ego Vehicle Dynamic
<p align='center'>
    <img src="/resources/results_map_frame/ego_vehicle_dynamic.gif" alt="drawing" width="800"/>
</p>

### Tracking Process in Car Frame
In this pipeline, LiDAR clustering, data association, and Kalman filtering are all carried out in the car_frame(`7/base_link`). Cluster centroids are expressed relative to the vehicle, and tracks represent how obstacles move with respect to the ego vehicle. This pipeline is useful for relative navigation and for debugging the tracking logic without worrying about global map consistency.

### Test Results

#### Scenario 1: Static Obstacles Noise Reduction
<p align='center'>
    <img src="/resources/results_car_frame/obstacles_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 2: Ego Vehicle Stationary
<p align='center'>
    <img src="/resources/results_car_frame/ego_vehicle_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 3: Ego Vehicle Dynamic
<p align='center'>
    <img src="/resources/results_car_frame/ego_vehicle_dynamic.gif" alt="drawing" width="800"/>
</p>

