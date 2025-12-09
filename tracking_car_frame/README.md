# Tracking Process in Car Frame
In this pipeline, LiDAR clustering, data association, and Kalman filtering are all carried out in the car_frame(`7/base_link`). Cluster centroids are expressed relative to the vehicle, and tracks represent how obstacles move with respect to the ego vehicle. This pipeline is useful for relative navigation and for debugging the tracking logic without worrying about global map consistency.

## Results

#### Scenario 1: Static Obstacles Noise Reduction
<p align='center'>
    <img src="/tracking_car_frame/results/obstacles_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 2: Ego Vehicle Stationary
<p align='center'>
    <img src="/tracking_car_frame/results/ego_vehicle_static.gif" alt="drawing" width="800"/>
</p>

#### Scenario 3: Ego Vehicle Dynamic
<p align='center'>
    <img src="/tracking_car_frame/results/ego_vehicle_dynamic.gif" alt="drawing" width="800"/>
</p>
