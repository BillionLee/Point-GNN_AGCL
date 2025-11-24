import tensorflow-gpu as tf

# 打印TensorFlow版本和GPU设备信息
print("TensorFlow版本:", tf.__version__)
print("检测到的GPU设备:", tf.config.experimental.list_physical_devices('GPU'))

# 基础GPU可用性测试
if tf.test.is_gpu_available():
    print("\nGPU可用性测试通过 [✓]")
    print("GPU设备名称:", tf.test.gpu_device_name())
else:
    print("\nGPU不可用 [!]")

# 创建计算图测试
with tf.device('/GPU:0'):
    a = tf.constant([1.0, 2.0, 3.0], shape=(3,), name='a')
    b = tf.constant([1.0, 2.0, 3.0], shape=(3,), name='b')
    c = a + b

# 运行会话测试
with tf.Session(config=tf.ConfigProto(log_device_placement=True)) as sess:
    result = sess.run(c)
    print("\n计算结果:", result)
    print("注意检查上方日志中的设备分配信息，应包含GPU标识")
