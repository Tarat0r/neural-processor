# Neural Processor

## Lab assignment and context

The project combines the results of two course labs in **Computer Systems Organization**:

- **Laboratory Work No. 1 — neural-network training.** A compact feed-forward classifier was trained to recognize three 7 × 7 binary shapes: circles, squares, and triangles. Its trained weights form the input model used here.
- **Laboratory Work No. 3 — neural processor.** The trained network was mapped onto a SystemC model of a parallel neural-network processor. The objective was to explore how a controller, memory, and several processing elements cooperate to calculate one network output.

The included model is therefore intentionally small: it makes the data flow, PE scheduling, and cycle accounting easy to inspect while preserving a real trained network from the previous lab.

The practical assignment for Laboratory Work No. 3 was to:

1. Develop an accelerator architecture that models the neural network produced in Laboratory Work No. 1, considering both parallel and pipelined execution.
2. Design the microarchitecture of the neural-processor functional units.
3. Define a network-description format and an algorithm for configuring/programming the processor.
4. Document the selected network, processor architecture, functional-unit microarchitecture, data/configuration formats, network-output algorithm, execution-time estimate, and compute-core utilization.

This repository contains the implementation and reproducible simulation produced for that assignment.

For the complete technical rendition of the original report—including all architecture, interface, configuration, execution, and benchmark details—see [Laboratory Work No. 3 report](docs/lab3-report.md).

## Original lab processor design

<p align="center">
  <img src="assets/lab-architecture.png" alt="Original neural-processor system architecture from the lab report" width="84%">
</p>

<p align="center">
  <strong>A compact SystemC model of a data-parallel neural-network inference accelerator.</strong><br>
  C++17 · SystemC · 7 processing elements by default
</p>

This repository turns a university computer-systems lab into a focused, reproducible project. It simulates inference for a small fully connected classifier trained on 7 × 7 shape images. A controller distributes neuron calculations across processing elements (PEs), each PE models one multiply-accumulate per clock cycle, and the controller gathers the results before advancing to the next layer.

> This is an educational simulation, not a synthesizable RTL implementation or a production inference runtime.

In the original lab architecture:

- The **I/O controller** accepts an image and the network configuration.
- The **memory controller** distributes the current activation layer and each PE's neuron range, then waits for all partial results.
- Each **processing element (PE)** calculates its assigned neuron outputs from activations and weights.
- A **weight-memory controller** fetches the required weights from ROM for each PE.
- The **broadcast bus**, shared memory, and multiplexer model the data movement between these blocks.

### Processing-element datapath

<p align="center">
  <img src="assets/pe-datapath.png" alt="Original processing-element datapath showing multiplier, adder, and activation function" height="480">
</p>

The PE datapath from the lab report makes the calculation explicit: multiply an input activation by its weight, add the product to the accumulator, then apply the activation function after the dot product is complete.

### I/O and memory-controller interface

<img src="assets/io-memory-interface.png" alt="Original I/O-controller to memory-controller interface signals from the lab report" width="100%">

The original interface transfers the start signal, image values, layer width, and layer count to the memory controller. The controller returns completion and output-result signals after inference.

### Inference workflow

1. The I/O controller supplies 49 pixel values and the network configuration.
2. The controller assigns output-neuron indices to PEs in a round-robin schedule.
3. Each PE accumulates `activation × weight` for its assigned neurons, modeling one MAC on each clock cycle, then applies a sigmoid activation.
4. The controller collects scores in neuron-index order and uses them as the input activation layer for the next stage.
5. After the final layer, the highest of the three scores selects `circle`, `square`, or `triangle`.

### Coursework deliverables in this repository

| Lab requirement | Repository evidence |
| --- | --- |
| Selected neural network | [Included model](#included-model), pretrained weights, and sample input |
| Processor architecture | Original lab diagrams and the [Architecture](#architecture) explanation |
| Functional-unit microarchitecture | `src/main.cpp` implements controller scheduling and PE work queues |
| Network format and configuration | Whitespace-delimited weight format described below; `--weights` and `--input` options |
| Network-output algorithm | [Inference workflow](#inference-workflow) and the SystemC implementation |
| Execution time and PE utilization | [Simulation statistics](#simulation-statistics) and configurable `NPU_PE_COUNT` |
| Observable simulation behaviour | [VCD waveform output](#waveform-output) |

## Architecture

<img src="assets/pe-topology.png" alt="Original processing-element topology from the lab report" width="72%">

- `Input sample` — a lab-format file containing a one-hot label followed by 49 pixel values.
- `Controller` — fans each neuron job across the PEs, collects results by neuron index, and propagates activations layer by layer.
- `Processing elements` — consume jobs independently and model a single multiply-accumulate operation per clock cycle.
- `Output` — reports the three classifier scores and the top prediction.

## Quick start

Prerequisites: a C++17 compiler, CMake 3.20+, and a built installation of [SystemC](https://systemc.org/overview/systemc/). Point `SYSTEMC_HOME` at the SystemC installation prefix—the directory that contains `include/` and `lib*/`. SystemC must be built with the same C++ language standard as this project (C++17).

```bash
export SYSTEMC_HOME=/path/to/systemc-2.3.3
cmake -S . -B build -DSYSTEMC_HOME="$SYSTEMC_HOME"
cmake --build build
./build/neural_processor
```

Run the executable from the repository root so its bundled data paths resolve. Use another compatible model or image with:

```bash
./build/neural_processor \
  --weights data/weights_14_1.weights \
  --input data/sample-circle.txt
```

Set the simulated parallelism at configure time:

```bash
cmake -S . -B build -DSYSTEMC_HOME="$SYSTEMC_HOME" -DNPU_PE_COUNT=14
cmake --build build
```

## Example output

The bundled `sample-circle.txt` and `weights_14_1.weights` produce the following result with seven PEs:

```text
Expected class from sample: circle

Simulation complete at 1120 ns
Topology: 49 inputs -> 14 hidden x 1 -> 3 outputs
Processing elements: 7
Scores: circle=0.643743 square=0.360363 triangle=0.005423
MAC operations: 728
Simulated clock cycles: 112
Prediction: circle
```

Run the automated smoke test after building:

```bash
ctest --test-dir build --output-on-failure
```

## Simulation statistics

The bundled 49 → 14 → 3 network performs **728 multiply-accumulate (MAC) operations** per input: 686 in the input-to-hidden layer and 42 in the hidden-to-output layer. Each MAC consumes one 10 ns clock cycle in the model.

| Processing elements | Simulated cycles | Simulated time | Speedup vs. 1 PE |
|--------------------:|-----------------:|---------------:|-----------------:|
|                   1 |              728 |        7.28 µs |            1.00× |
|         7 (default) |              112 |        1.12 µs |            6.50× |
|                  14 |               63 |         630 ns |           11.56× |

These figures use the bundled input and weights. They are deterministic model timings, not measurements of host-machine runtime.

## Waveform output

Generate a Value Change Dump (VCD) file for the default simulation:

```bash
./build/neural_processor --trace wave
# creates wave.vcd
```

Open `wave.vcd` in GTKWave or another VCD viewer. The trace includes the clock plus `busy`, `current_layer`, `layer_neurons`, and `completed_neurons`; together they show layer dispatch and completion progress. VCD files are ignored by Git.

## Included model

The bundled data is the trained lab model and a validation image:

| Item             | Value                              |
|------------------|------------------------------------|
| Input            | 7 × 7 binary image (49 values)     |
| Hidden layers    | 1                                  |
| Hidden neurons   | 14                                 |
| Outputs          | 3 (`circle`, `square`, `triangle`) |
| Activation       | Sigmoid                            |
| Default PE count | 7                                  |

Weight files are whitespace-delimited despite their original lab `.csv` naming. Their header is `input_side`, `hidden_layer_count`, `output_count`, then `hidden_layer_width`; the remaining values are ordered layer by layer.

## Lab benchmark capture

The original lab run below shows the same 49 → 14 → 3 model simulated with seven processing elements. It completed one sample in 238 reported clock cycles, with zero errors in that one-sample run. This is historical coursework evidence rather than a current performance guarantee.

<p align="center">
  <img src="assets/benchmark-7-pe.png" alt="Terminal capture of the original seven-CPU SystemC lab simulation" width="100%">
</p>

## Project layout

```text
.
├── assets/                 # Architecture and benchmark images from the lab report
├── data/                   # Pretrained model and example 7 × 7 sample
├── docs/lab3-report.md     # Complete technical rendition of the Lab 3 report
├── src/main.cpp            # SystemC model, scheduler, model and sample loaders
├── CMakeLists.txt          # Portable CMake build configuration
├── LICENSE                 # MIT
└── README.md
```

## Reproducibility notes

- Each PE receives dedicated job and result FIFOs; neuron work is assigned round-robin.
- The model intentionally has no bias terms because it retains the trained lab weight format.
- The simulator validates model dimensions and input size before elaboration, and returns a non-zero exit code for invalid files.
