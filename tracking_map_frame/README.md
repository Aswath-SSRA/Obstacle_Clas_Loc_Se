# Tracking Process in Map Frame

In this pipeline, LiDAR clusters are first transformed into the global map frame(`map`) using TF tree. The tracking process then operates directly in the map frame. Each track’s position and velocity are expressed in global coordinates, which makes it possible to distinguish truly static objects (fixed in the map) from moving ones and to analyze trajectories over longer time horizons. This is the final, world-referenced version of the system.

## Results

#### Scenario 1: Static Obstacles Noise Reduction
<p align='center'>
    <img src="/tracking_map_frame/results/obstacles_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 2: Ego Vehicle Stationary
<p align='center'>
    <img src="/tracking_map_frame/results/ego_vehicle_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 3: Ego Vehicle Dynamic
<p align='center'>
    <img src="/tracking_map_frame/results/ego_vehicle_dynamic.gif" alt="drawing" width="800"/>
</p>
