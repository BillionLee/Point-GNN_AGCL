---
{}
---
<div style="padding: 1.2em 1em; font-size: 1.8rem; text-align: center; border-radius: 6px; font-weight: 700; background: linear-gradient(105deg, #642B73, #C6426E); color: #CCCCCF;">
Point-GNN 实验记录
</div>
### 安装调试过程

pointgnn_MASTER是代码的源文件，数据集的路径是/media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets

项目的路径是/media/dell/home/dell/lixiuping/Point-GNN，并且需要GPU运行，但是pointgnn项目的代码是基于tensorflow-gpu== 1.15.0来写的，我现在的Linux服务器中的cuda版本是11.3，并且并且GPU是一块A6000，

现在的Linux环境是

```

(pointgnn) dell@dell-Precision-7920-Tower:/media/dell/home/dell/lixiuping/Point-GNN$ nvidia-smi

Wed Feb 19 10:36:25 2025

+-----------------------------------------------------------------------------------------+

| NVIDIA-SMI 565.57.01 Driver Version: 565.57.01 CUDA Version: 12.7 |

|-----------------------------------------+------------------------+----------------------+

| GPU Name Persistence-M | Bus-Id Disp.A | Volatile Uncorr. ECC |

| Fan Temp Perf Pwr:Usage/Cap | Memory-Usage | GPU-Util Compute M. |

| | | MIG M. |

|=========================================+========================+======================|

| 0 NVIDIA RTX A6000 On | 00000000:B3:00.0 On | Off |

| 32% 61C P0 87W / 300W | 1215MiB / 49140MiB | 7% Default |

| | | N/A |

+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+

| Processes: |

| GPU GI CI PID Type Process name GPU Memory |

| ID ID Usage |

|=========================================================================================|

| 0 N/A N/A 1906 G /usr/lib/xorg/Xorg 39MiB |

| 0 N/A N/A 13274 G /usr/lib/xorg/Xorg 144MiB |

| 0 N/A N/A 14240 G /usr/bin/gnome-shell 159MiB |

| 0 N/A N/A 15405 G ...in/bin/sunloginclient --cmd=autorun 7MiB |

| 0 N/A N/A 15828 G ...) Chrome/58.0.3029.81 Safari/537.36 4MiB |

| 0 N/A N/A 16108 G ...en=2143690CF6120824915483010FBFE875 28MiB |

| 0 N/A N/A 238241 C+G /opt/todesk/bin/ToDesk_Session 377MiB |

| 0 N/A N/A 241980 G /usr/lib/firefox/firefox 340MiB |

+-----------------------------------------------------------------------------------------+

(pointgnn) dell@dell-Precision-7920-Tower:/media/dell/home/dell/lixiuping/Point-GNN$ nvcc -V

nvcc: NVIDIA (R) Cuda compiler driver

Copyright (c) 2005-2021 NVIDIA Corporation

Built on Mon_May__3_19:15:13_PDT_2021

Cuda compilation tools, release 11.3, V11.3.109

Build cuda_11.3.r11.3/compiler.29920130_0

(pointgnn) dell@dell-Precision-7920-Tower:/media/dell/home/dell/lixiuping/Point-GNN$

```


查阅后发现TensorFlow 1.15与 CUDA 11.3是不兼容的，但我是不希望改变我现有的 CUDA版本以及环境，希望能够升级TensorFlow 版本来匹配现有的服务器版本，现在这个项目我是在conda环境下运行的，环境名为(pointgnn)


**更改的内容**

summary_util.py
```
"""This file implements utility functions for tensorflow summary."""

import tensorflow as tf
from tensorboard import summary as summary_lib

def write_summary_scale(key, value, global_step, summary_dir):
    """Write a scale summary to summary_dir."""
    writer = tf.summary.create_file_writer(summary_dir)  # Updated line
    with writer.as_default():  # New context management
        tf.summary.scalar(key, value, step=global_step)

def write_summary(summary, global_step, summary_dir):
    """Write a summary to summary_dir."""
    writer = tf.summary.create_file_writer(summary_dir)  # Updated line
    with writer.as_default():  # New context management
        tf.summary.scalar(summary.tag, summary.value[0].simple_value, step=global_step)

```

凡是出现了`tf.Variable`都需要将：
```
import tensorflow as tf
```
替换为：
```
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# 使用 tf.Variable
variable = tf.Variable(initial_value=1.0)  # 继续使用 tf.Variable()
```

凡是出现了`tf.Session`都需要将：
```
import tensorflow as tf
```
替换为：
```
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# 然后你的代码继续使用 tf.Session 和 tf.Variable
sess = tf.Session()  # 继续使用 tf.Session()
```

### 运行过程

```
python3 run.py checkpoints/car_auto_T3_train/ --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets
```

![[2025-02-06.png]]

```
python3 run.py checkpoints/car_auto_T3_trainval/ --test --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets
```

![[Point-GNN 实验记录.png]]


```
cd kitti_native_evaluation
cmake ./
make
```

```
evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/test01
```


![[Point-GNN 实验记录-1.png]]



xx


```
pip install --upgrade pip
```

```
python3 -m pip install -e .
```

```
docker exec -it 121ab7085049 /bin/bash
```



```
python3 run.py checkpoints/car_auto_T3_my_train/ --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets
```

![[Point-GNN 实验记录-2.png]]




```
cd kitti_native_evaluation
cmake ./
make
```
![[Point-GNN 实验记录-3.png]]



```
evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval
```



```
 ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval
```


```
(pointgnn) dell@dell-Precision-7920-Tower:/media/dell/home/dell/lixiuping/Point-GNN/kitti_native_evaluation$ ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval
  done.
car_detection_AP : 90.603088 88.826553 88.028130
fontconfig: Didn't find expected font family. Perhaps URW Type 1 fonts need installing? when opening font Helvetica, trying default
sh: 1: pdfcrop: not found
car_orientation_AOS : 41.801159 39.235146 39.510033
fontconfig: Didn't find expected font family. Perhaps URW Type 1 fonts need installing? when opening font Helvetica, trying default
sh: 1: pdfcrop: not found
car_detection_BEV_AP : 88.703629 79.045982 78.405418
fontconfig: Didn't find expected font family. Perhaps URW Type 1 fonts need installing? when opening font Helvetica, trying default
sh: 1: pdfcrop: not found
car_orientation_BEV_AHS : 38.506348 34.816177 34.146729
fontconfig: Didn't find expected font family. Perhaps URW Type 1 fonts need installing? when opening font Helvetica, trying default
sh: 1: pdfcrop: not found
car_detection_3D_AP : 82.274704 72.787491 66.469437
fontconfig: Didn't find expected font family. Perhaps URW Type 1 fonts need installing? when opening font Helvetica, trying default
sh: 1: pdfcrop: not found
car_orientation_3D_AHS : 35.759335 32.358513 29.130352
fontconfig: Didn't find expected font family. Perhaps URW Type 1 fonts need installing? when opening font Helvetica, trying default
sh: 1: pdfcrop: not found
```

![[Point-GNN 实验记录-4.png]]


![[Point-GNN 实验记录-5.png]]


重新运行一遍
```
python3 train.py configs/car_auto_T3_my_train_train_config configs/car_auto_T3_my_train_config --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --dataset_split_file /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/train_car.txt
```

```
tensorboard --logdir=./train_dir
```


```
conda activate pointgnn
```

训练完了

![[Point-GNN 实验记录-6.png]]

然后运行

```
python3 run.py checkpoints/car_auto_T3_train/ --dataset_root_dir DATASET_ROOT_DIR --output_dir DIR_TO_SAVE_RESULTS
```

```
python3 run.py checkpoints/car_auto_T3_my_train/ --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --output_dir /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval
```


![[Point-GNN 实验记录-7.png]]



```
cd kitti_native_evaluation
cmake ./
make
```

```
 ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval
```


结果如下
![[Point-GNN 实验记录-8.png]]
效果不尽人意
重新运行

```
 ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_train_eval
```

##### 2025-03-17 09:40

pointgnn的代码运行时间太长了，考虑直接缩短运行的时间，~~比如数据集裁剪至1/10，~~，实际操作是手动编辑train_car.txt文件，只保留大约1/3的样本ID，train_car_1_10.txt，并且将原本的` "max_steps": 1400000,`改为` "max_steps": 300000,`

`car_auto_T3_my_train_train_config`文件更改处
将原本的` "max_steps": 1400000,`改为` "max_steps": 300000,`
将原本的` "train_dataset": "train_car.txt",,`改为`"train_dataset": "train_car_1_3.txt",`

##### 2025-03-18 10:19

`car_auto_T3_my_train_train_config`文件更改处
将原本的` "max_steps": 1400000,`改为` "max_steps": 300000,`
将原本的` "train_dataset": "train_car.txt",,`改为`"train_dataset": "train_car_1_3.txt",`
然后运行，开始时间10:20
```
python3 train.py configs/car_auto_T3_my_train_train_config configs/car_auto_T3_my_train_config --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --dataset_split_file /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/train_car_1_3.txt
```
出错如下
```
Instructions for updating:
Use standard file utilities to get mtimes.
Traceback (most recent call last):
  File "train.py", line 659, in <module>
    global_step=results['step'])
NameError: name 'results' is not defined
```
于是把`checkpoints`下面的`car_auto_T3_my_train`文件夹删除，再重新运行即可，开始时间是10:29，还是出错了，错误提示主要说明在计算 mAP 指标时，模型输出的预测概率出现了 NaN（不是数字），而断言要求这些概率必须在 [0, 1] 范围内。常见原因是 配置文件中“initial_lr”设置为 0.125，这对于某些情况可能过高，容易引发梯度爆炸或数值不稳定。可以尝试将学习率调低，例如调到 0.01 或更低。于是
将原本的` "initial_lr": 0.125,`改为` "initial_lr": 0.05,`
重新运行 10:56，正常运行11:01，预计运行20小时！
运行了约26小时，14:51.
然后运行
```
python3 run.py checkpoints/car_auto_T3_my_train/ --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --output_dir /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval_1_3
```
![[Point-GNN 实验记录-9.png]]





```
cd kitti_native_evaluation
cmake ./
make
```

```
 ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN/results/car_auto_T3_my_train_eval_1_3
```
![[Point-GNN 实验记录-10.png]]

### 改进过程

file:C:\Users\lxp6\Desktop\temp\修改后的Point-GNN代码.txt


```
conda activate pointgnn
```


```
python3 train.py configs/car_auto_T3_my_train_train_config configs/car_auto_T3_my_train_config --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --dataset_split_file /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/train_car_1_3.txt
```

运行中途停止了
![[Point-GNN 实验记录-11.png]]

然后运行

```
python3 run.py checkpoints/car_auto_T3_my_train/ --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --output_dir /media/dell/home/dell/lixiuping/Point-GNN_Feature_learning/results/car_auto_T3_my_train_eval_1_3
```

![[Point-GNN 实验记录-14.png]]

```
cd kitti_native_evaluation
cmake ./
make
```



>[!note] Note
>要解决这个问题，最简单的方式是**删除之前的缓存文件，然后重新执行 cmake**
`rm -rf CMakeCache.txt CMakeFiles/`



![[Point-GNN 实验记录-15.png]]
###### 继续运行
```
 ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN_Feature_learning/results/car_auto_T3_my_train_eval_1_3
```

![[Point-GNN 实验记录-16.png]]





###### 重新运行跑完整数据

先删除
`checkpoints/car_auto_T3_my_train`以及`results/car_auto_T3_my_train_eval_1_3`中的内容
再运行


```
python3 train.py configs/car_auto_T3_my_train_train_config configs/car_auto_T3_my_train_config --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --dataset_split_file /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/3DOP_splits/train_car_1_3.txt
```

![[Point-GNN 实验记录-17.png]]

![[Point-GNN 实验记录-18.png]]

然后运行

```
python3 run.py checkpoints/car_auto_T3_my_train/ --dataset_root_dir /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets --output_dir /media/dell/home/dell/lixiuping/Point-GNN_Feature_learning/results/car_auto_T3_my_train_eval_1_3
```
![[Point-GNN 实验记录-19.png]]

```
cd kitti_native_evaluation
```

删除之前的缓存文件，然后重新执行 cmake
```
rm -rf CMakeCache.txt CMakeFiles/
```

```
cmake ./
make
```

![[Point-GNN 实验记录-20.png]]

```
 ./evaluate_object_offline /media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets/labels/training/label_2/ /media/dell/home/dell/lixiuping/Point-GNN_Feature_learning/results/car_auto_T3_my_train_eval_1_3
```

![[Point-GNN 实验记录-21.png]]

![[Point-GNN 实验记录-22.png]]


