# Federated Learning with Locally Learned Spiking Neural Networks


## Overview

This repository implements a federated learning framework for Spiking Neural Networks (SNNs) that uses layer-wise local learning.

Instead of conventional end-to-end backpropagation, each layer is trained independently using local information (goodness scores and classification loss computed at that layer). Clients perform local updates and periodically send layer-wise parameters to a central server, which aggregates them with sample-size-weighted FedAvg. This design reduces the need for global gradient propagation while preserving the event-driven, energy-efficient nature of SNNs.

The method is evaluated on two neuromorphic benchmarks: SHD (Spiking Heidelberg Digits) and DVS-Gesture.

---

## Method Summary

- 4-layer convolutional SNN with LIF neurons
- Channel progression: 100 → 200 → 400 → 400
- Depth-dependent leak factor β (0.55 → 0.90)
- Each layer has its own optimizer and is updated independently
- Federated aggregation is performed per layer using FedAvg

---

## Experimental Setup

Experiments are conducted on the SHD and DVS-Gesture datasets under two client configurations:

- Scenario A: 3 clients (1 participates in each communication round)
- Scenario B: 15 clients (5 participate in each communication round)

Training runs for 10 and 50 communication rounds for SHD and DVS-Gesture, respectively. Each client performs 10 local epochs on SHD and 2 local epochs on DVS-Gesture. Both IID and Non-IID data partitions are evaluated. Non-IID partitions are generated using a Dirichlet distribution with concentration parameters α = 0.1, 0.5, and 1.0. All layers use the AdamW optimizer with learning rate 0.002 and weight decay 5×10⁻⁴. Batch size is set to 64 for SHD and 16 for DVS-Gesture.
