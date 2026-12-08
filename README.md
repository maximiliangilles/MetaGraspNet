# MetaGraspNetV2
<p align="center">
<img src="./media/Title Image.png" width="100%">
</p>


# Download Dataset
## Download MetaGraspNetV2
You can download  the  **synthetic dataset (MGN-Sim)** from [Link](https://nx25922.your-storageshare.de/s/pDik4DYzps2grKC). Unzip and save in `./dataset_sim`.


You can download the **real world dataset (MGN-Real)** set from [Link](https://nx25922.your-storageshare.de/s/HPe2eYGGJGz6rqd). Unzip and save in `./dataset_real`.

### Previous Versions
You can download the previous version the synthetic dataset from [Link](https://nx25922.your-storageshare.de/s/NJ5AWyYe2tB3aGj). 
*Please Note: Not recommended, please most recent version for new projects.*


## Download MetaGraspNet
**Please Note:** We recommend working with MetaGraspNetV2 data (see above).

You can download the **synthetic dataset** from [Link](https://nx25922.your-storageshare.de/s/t27q8mmbDe4WpNG). Unzip and save in `./dataset_sim`.

You can download the **real world dataset** set from [Link](https://nx25922.your-storageshare.de/s/nCqtsgAZWtP3fCz). Unzip and save in `./dataset_real`.


# Citation

Please consider citing the comprehensive **journal version**.

## MetaGraspNetV2 - Journal Version Open Access ([Link to Paper](https://ieeexplore.ieee.org/document/10309974))

```
@ARTICLE{metagraspnetv2,
  author={Gilles, Maximilian and Chen, Yuhao and Zeng, Emily Zhixuan and Wu, Yifan and Furmans, Kai and Wong, Alexander and Rayyes, Rania},
  journal={IEEE Transactions on Automation Science and Engineering}, 
  title={MetaGraspNetV2: All-in-One Dataset Enabling Fast and Reliable Robotic Bin Picking via Object Relationship Reasoning and Dexterous Grasping}, 
  year={2023},
  volume={},
  number={},
  pages={1-19},
  doi={10.1109/TASE.2023.3328964}}
```
[![Watch the video](./media/ssmp.gif)](https://www.youtube.com/watch?v=jH2JzviqEhc&list=PLljFMQdU8e8oXW9nBbXu96Wy2fYpFAVUz) 
[![Watch the video](./media/pj.gif)](https://www.youtube.com/watch?v=jH2JzviqEhc&list=PLljFMQdU8e8oXW9nBbXu96Wy2fYpFAVUz)

## MetaGraspNet - Conference Version ([Link to Paper](https://ieeexplore.ieee.org/document/9926427))

```
@INPROCEEDINGS{metagraspnet,
    title     = {{MetaGraspNet}: A Large-Scale Benchmark Dataset for Scene-Aware
Ambidextrous Bin Picking via Physics-based Metaverse Synthesis},
    author    = {Maximilian, Gilles and Chen, Yuhao and Winter, Tim Robin and Zeng, E. Zhixuan and Wong, Alexander},
    year      = {2022},
    booktitle = {IEEE International Conference on Automation Science and Engineering (CASE)}
}
```

# Dataset
<p align="center">
<img src="./media/gille2.png" width="70%">
</p>



## Visualizing Synthetic And Real World Scenes and Exploring the Labels 
You can visualize scenes in 2D and 3D. For visualizing the **real world data**, add `--real_data`,  `--real_data_grasps`, or `--real_data_amodal` (MetaGraspNetV2) argument in 2D.
### Real 2D
```
python Scripts/visualize_2d.py --data_root ./dataset_real --viewpt 3 --scene 418 --real_data --real_data_grasps --visualize_layout --real_data_amodal
```
<p align="center">
<img src="./media/418_all.jpg" width="70%">
</p>


### Synthetic 2D
```
python Scripts/visualize_2d.py --data_root ./dataset_sim --scene 1557 --viewpt 0 --visualize_layout
```

<p align="center">
<img src="./media/labels_synth_1557.jpg" width="70%">
</p>

### Real/ Synthetic 3D

```
python ./Scripts/colored_pcl.py --data_root ./dataset_real --scene 418 --viewpt 3

python ./Scripts/colored_pcl.py --data_root ./dataset_sim --scene 1557 --visualize_parallel_gripper --colorize_per_score analytical --viewpt 0
```
<p align="center">
<img src="./media/PCL.png" width="70%">
</p>


# Models
You can download the models from [Link](https://nx25922.your-storageshare.de/s/9KrFffzwoTmtapR). A config file of the labels is [here](./models/ifl_labels.py). Copy the models in the `./models/models_ifl` folder.

We advise to use [meshlab](https://www.meshlab.net/#download) for viewing the .obj meshes. 


# Dataset Structure
## Scene Structure
The groundtruth for each viewpoint is contained in `.../scene*/*_scene.hdf5` file. You can read it with [h5ls](https://www.rdocumentation.org/packages/rhdf5/versions/2.16.0/topics/h5ls).

```
h5ls ./dataset_sim/scene0/0_scene.hdf5
```
The file is structured as follows
<font size="1"> 
```
    |>camera
       |>poses_relative_to_world
    |>keypts
      |>com
        |>keypts_relative_to_camera
        |>object_id
      |>byhand
        |>keypts_relative_to_camera
        |>object_id
        |>occluded_keypts_relative_to_camera
        |>occluded_object_id
    |>non_colliding_grasps
      |>paralleljaw
        |>contact_poses_relative_to_camera
        |>contact_width
        |>franka_poses_relative_to_camera
        |>object_id
        |>score_analytical
        |>score_simulation
        |>score_wrench
      |>suctioncup
        |>contact_poses_relative_to_camera
        |>object_id
        |>score_analytical
        |>score_simulation
        |>suction_poses_relative_to_camera
    |>objects
      |>bbox_loose
      |>categories
      |>poses_relative_to_camera
```
</font>

## Model Structure

```
h5ls ./models_ifl/064/textured.obj.h5ls
```
The file is structured as follows
<font size="1"> 
```
    |>grasps
      |>paralleljaw
        |>pregrasp_transform
        |>quality_score
        |>quality_score_simulation
      |>suctioncup
        |>pregrasp_transform
        |>quality_score
    |>keypts
      |>byhand
      |>com
```
</font>

# Visualize Object 
You can explore the individuals objects labels with:

**Parallel-Jaw Grasp Labels**
```
python ./Scripts/visualize_labels.py --root ./models --dataset_name models_ifl --object 064 --parallel_grasps --simulation --score_min 0.8 --max_grasps 100
```

**Vacuum Grasp Labels**
```
python ./Scripts/visualize_labels.py --root ./models --dataset_name models_ifl --object 064 --suction_grasps --analytical --max_grasps 500
```

**Keypoints**
```
python ./Scripts/visualize_labels.py --root ./models --dataset_name models_ifl --object 008 --keypts_byhand
```
**Center of Mass**
```
python ./Scripts/visualize_labels.py --root ./models --dataset_name models_ifl --object 008 --keypts_com
```


# License
The dataset is under **CC BY-NC-SA 3.0 license**. You may only use the database for academic purposes. Any kind of commercial or military usage forbidden. For more details [see](https://creativecommons.org/licenses/by-nc-sa/3.0/).

# Project History
**MetaGraspNet_v0:** Early preprint (2021) of MetaGraspNet project [here](https://arxiv.org/abs/2112.14663). We do not recommend to cite this version!

**MetaGraspNet:** Conference version (IEEE CASE 2022) of our MetaGraspNet project [here](https://ieeexplore.ieee.org/document/9926427).

**MetaGraspNetV2:** Comprehensive journal version (IEEE T-ASE 2023) of our MetaGraspNet project [here](https://ieeexplore.ieee.org/document/10309974).
