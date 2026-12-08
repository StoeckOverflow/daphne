#!/usr/bin/env python3
"""K-means using TensorFlow CPU operations."""
import os
from time import perf_counter

import tensorflow as tf

from workload import load_inputs, write_result


def main():
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("BENCHMARK_THREADS", "1")))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    args, X, C, read_seconds = load_inputs()
    start = perf_counter()
    if args.input.suffix == ".mtx":
        X = X.toarray()
    X = tf.convert_to_tensor(X, dtype=tf.float64)
    C = tf.convert_to_tensor(C, dtype=tf.float64)
    conversion_seconds = perf_counter() - start
    start = perf_counter()
    for _ in range(args.iterations):
        D = -2.0 * tf.matmul(X, C, transpose_b=True) + tf.transpose(tf.reduce_sum(C * C, axis=1, keepdims=True))
        P = tf.cast(D <= tf.reduce_min(D, axis=1, keepdims=True), tf.float64)
        P = P / tf.reduce_sum(P, axis=1, keepdims=True)
        counts = tf.transpose(tf.reduce_sum(P, axis=0, keepdims=True))
        empty = tf.cast(counts == 0.0, tf.float64)
        C = tf.matmul(P, X, transpose_a=True) / (counts + empty) + C * empty
    # Materialize before stopping the timer, also for an asynchronously executing backend.
    C = C.numpy()
    iteration_seconds = perf_counter() - start
    write_result(args, C, read_seconds, conversion_seconds, iteration_seconds)


if __name__ == "__main__":
    main()
