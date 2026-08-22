# Laboratory Work No. 3 — Neural Processor

> Technical rendition of the original report for **Computer Systems Organization**, Faculty of Software Engineering and Computer Engineering, ITMO University, Saint Petersburg, 2024. The administrative cover-sheet details are intentionally omitted; all technical material, measurements, and figures are preserved here in a repository-friendly form.

## Assignment

The assignment was to develop a computing architecture that models the neural network obtained in Laboratory Work No. 1. The work had to consider parallel and pipelined computation, then deliver:

1. An architecture for the neural-network processor.
2. The microarchitecture of its functional units.
3. A network-description format and a configuration/programming algorithm.
4. A report covering the chosen network, architecture, parallelization/pipelining, unit microarchitecture, data and configuration formats, inference algorithm, execution-time estimate, and compute-core utilization.

## Network used by the lab

The processor evaluates the classifier trained in Laboratory Work No. 1. Its input is a 7 × 7 shape image, represented by 49 values, and its output classifies the image as a circle, square, or triangle.

The report's reference configuration is named `14_1`:

| Property | Value |
| --- | --- |
| Input | 7 × 7 image / 49 values |
| Hidden-layer count | 1 |
| Hidden-layer width | 14 neurons |
| Output layer | 3 neurons / shape classes |

### Network description and configuration

<p align="center">
  <img src="../assets/network-description-format.png" alt="Original network-description format diagram" height="360">
</p>

The original format records the number of layers, the number of neurons in each layer, and the matrix describing the network vertices. In the repository implementation, the corresponding whitespace-delimited weights file begins with:

```text
input_side
hidden_layer_count
output_count
hidden_layer_width
... weight values, ordered layer by layer
```

The I/O controller receives both this configuration and an input image, then transfers them to the memory controller.

## Processor architecture

<p align="center">
  <img src="../assets/lab-architecture.png" alt="Original neural processor architecture from the lab report" width="84%">
</p>

The processor described in the report has the following components:

- **I/O controller** — receives images and network configuration and transfers them to operational memory.
- **Memory controller** — broadcasts the current layer and the assigned vertex/neuron indices to every compute core; it starts the next layer after collecting the current layer's results.
- **Processing element (PE)** — computes assigned neuron outputs. Its vertex controller prepares the data needed for calculation.
- **Weight-memory controller** — loads the needed weights from ROM for each PE.
- **Broadcast bus, shared memory, and multiplexer** — provide the modeled interconnect and result movement.

### Processing-element microarchitecture

<p align="center">
  <img src="../assets/pe-datapath.png" alt="Processing element datapath with multiplier, adder, and activation function" height="480">
</p>

Each neuron calculation uses a multiplier, adder, and activation-function block. The PE multiplies activations by weights, accumulates the products, and applies the activation function to produce the neuron result.

### PE and local-memory topology

<p align="center">
  <img src="../assets/pe-topology.png" alt="Processing elements and local memories connected by a bus matrix" width="72%">
</p>

The topology diagram shows each PE paired with local memory and connected through a bus matrix to the I/O controller and shared memory.

## Signals between modules

### I/O controller ↔ memory controller

<img src="../assets/io-memory-interface.png" alt="I/O controller to memory controller signals" width="100%">

| Signal | Type | Direction / meaning |
| --- | --- | --- |
| `cycle_count` | integer | Counts elapsed clock cycles from the beginning of operation. |
| `start_IO` | Boolean | Starts the I/O transfer. |
| `image` | floating point | Transfers image pixels. |
| `neuron_size_IO` | integer | Transfers the input neural-layer size. |
| `layer_count_IO` | integer | Transfers the layer count for the current job. |
| `done_IO` | Boolean | Reports completion of the I/O operation. |
| `result_IO` | floating point | Returns processed output values. |

### Memory controller ↔ processing elements

<p align="center">
  <img src="../assets/memory-pe-interface.png" alt="Memory controller to processing element signals" width="68%">
</p>

| Signal | Type | Meaning |
| --- | --- | --- |
| `start[n]` | Boolean array | Starts PE `n`. |
| `layer[n]` | floating-point array | Sends activation-layer values to PE `n`. |
| `job_begin[n]`, `job_end[n]` | integer arrays | Define the inclusive/exclusive work range for PE `n`. |
| `k[n]` / `step` | integer | Identifies the current network-processing step. |
| `neuron_size[n]` | integer array | Sends layer width. |
| `layer_count[n]` | integer array | Sends total hidden-layer count. |
| `res[n]` | floating-point array | Returns PE results. |
| `done[n]` | Boolean array | Reports PE completion. |
| `global_done` | Boolean | Indicates that every PE has finished the layer. |

The report also lists the companion I/O signals `start_IO`, `image`, `neuron_size_IO`, `layer_count_IO`, `done_IO`, and `result_IO` alongside this controller/PE boundary because they coordinate the full transaction.

## Layer-calculation algorithm

For each network layer, the architecture performs the following sequence:

1. The memory controller broadcasts the previous layer's values and the vertices each core must calculate.
2. Each PE's weight-memory controller loads the required ROM weights. The report notes this load specifically for the first layer.
3. The multiplier, adder, and activation-function blocks calculate the assigned vertices and forward results to the multiplexer.
4. The memory controller collects all results. If another layer remains, the same sequence repeats with the new layer.

The repository's SystemC implementation follows the same mapping: it distributes neuron jobs across PEs, calculates a weighted sum and sigmoid, gathers ordered results, then advances to the next layer.

## Parallelization and core utilization

The report's scheduling principle is direct neuron-level parallelism. PEs calculate separate neurons of the same layer concurrently.

- If the number of neurons is divisible by the number of cores, all cores receive equal work and the layer can ideally run `N` times faster than a one-core version with `N` cores.
- If it is not divisible, some PEs become idle for that layer; this imbalance does not constrain scheduling in following layers.
- For the 14-neuron hidden layer, utilization is highest when the PE count is 14: each PE calculates one hidden neuron.

## Original report measurements

The report measured the `14_1` network with varying numbers of compute cores. These are the **original lab measurements**, not the timing model of the cleaned standalone simulator in this repository.

| Cores | Reported cycles |
| ---: | ---: |
| 1 | 868 |
| 2 | 503 |
| 3 | 388 |
| 4 | 338 |
| 5–6 | 288 |
| 7–13 | 238 |
| 14–50 | 188 |

The report highlights three representative runs:

| Network | Core count | Reported cycles | Observation |
| --- | ---: | ---: | --- |
| `14_1` | 1 | 868 | One core calculates each tested shape. |
| `14_1` | 7 | 238 | Parallel calculation of one image. |
| `14_1` | 49 | 188 | No improvement beyond the 14-core saturation point. |

<p align="center">
  <img src="../assets/benchmark-1-pe.png" alt="Original one-processing-element SystemC lab output" width="100%">
</p>

<p align="center">
  <img src="../assets/benchmark-7-pe.png" alt="Original multi-processing-element SystemC lab output" width="100%">
</p>

The central result is that performance improves as core count increases only until it matches the active layer's width. For `14_1`, the optimum is 14 active cores and 188 reported cycles; adding cores beyond 14 does not reduce the execution time because no additional hidden-layer neurons are available.

## Relationship to the standalone simulator

The repository's [simulation statistics](../README.md#simulation-statistics) are intentionally separate from the figures above. The standalone model makes one multiply-accumulate consume one 10 ns cycle and uses dedicated FIFO queues, so it reports 728, 112, and 63 cycles for 1, 7, and 14 PEs respectively. It preserves the report's architectural principles while using a simpler, reproducible timing model.

## Conclusion from the report

The report concluded that the developed architecture successfully models a neural network using an I/O controller, memory controller, memory, and compute cores. It documents the per-layer data flow from broadcast to result collection and demonstrates that parallelism is effective up to the point where the number of active cores matches the number of neurons in the layer. The `14_1` configuration reaches the best measured result—188 cycles—at 14 cores, while additional cores remain underutilized. The architecture was assessed as a useful basis for future computing-system optimizations.
