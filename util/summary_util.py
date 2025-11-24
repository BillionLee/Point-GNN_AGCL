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
