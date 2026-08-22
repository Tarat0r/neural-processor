// SPDX-License-Identifier: MIT
// A compact SystemC model of a data-parallel neural-network inference engine.

#include <systemc>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef NPU_PE_COUNT
#define NPU_PE_COUNT 7
#endif

namespace {

using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;

constexpr std::array<const char*, 3> kClassNames = {"circle", "square", "triangle"};
constexpr int kPeCount = NPU_PE_COUNT;

double sigmoid(double value) {
    return 1.0 / (1.0 + std::exp(-value));
}

class NetworkModel {
public:
    static NetworkModel load(const std::string& filename) {
        std::ifstream input(filename);
        if (!input) {
            throw std::runtime_error("Cannot open weights file: " + filename);
        }

        NetworkModel model;
        if (!(input >> model.input_side_ >> model.hidden_layers_ >> model.output_size_
              >> model.hidden_size_)) {
            throw std::runtime_error("Weights header is incomplete: " + filename);
        }
        if (model.input_side_ == 0 || model.hidden_layers_ == 0 || model.output_size_ == 0 ||
            model.hidden_size_ == 0) {
            throw std::runtime_error("Weights header contains a zero-sized layer: " + filename);
        }

        model.weights_.resize(model.hidden_layers_ + 1);
        model.weights_[0] = read_matrix(
            input, model.hidden_size_, model.input_side_ * model.input_side_, filename);

        for (std::size_t layer = 1; layer < model.hidden_layers_; ++layer) {
            model.weights_[layer] =
                read_matrix(input, model.hidden_size_, model.hidden_size_, filename);
        }
        model.weights_.back() =
            read_matrix(input, model.output_size_, model.hidden_size_, filename);

        return model;
    }

    std::size_t input_size() const { return input_side_ * input_side_; }
    std::size_t input_side() const { return input_side_; }
    std::size_t hidden_layers() const { return hidden_layers_; }
    std::size_t hidden_size() const { return hidden_size_; }
    std::size_t output_size() const { return output_size_; }
    const Matrix& layer_weights(std::size_t layer) const { return weights_.at(layer); }

    std::size_t mac_operations() const {
        std::size_t operations = 0;
        for (const Matrix& layer : weights_) {
            for (const Vector& neuron : layer) {
                operations += neuron.size();
            }
        }
        return operations;
    }

private:
    static Matrix read_matrix(std::istream& input, std::size_t rows, std::size_t columns,
                              const std::string& filename) {
        Matrix matrix(rows, Vector(columns));
        for (auto& row : matrix) {
            for (double& weight : row) {
                if (!(input >> weight)) {
                    throw std::runtime_error("Weights file ends early: " + filename);
                }
            }
        }
        return matrix;
    }

    std::size_t input_side_ = 0;
    std::size_t hidden_layers_ = 0;
    std::size_t output_size_ = 0;
    std::size_t hidden_size_ = 0;
    std::vector<Matrix> weights_;
};

struct Sample {
    Vector expected;
    Vector pixels;

    static Sample load(const std::string& filename, std::size_t expected_pixels) {
        std::ifstream input(filename);
        if (!input) {
            throw std::runtime_error("Cannot open input sample: " + filename);
        }

        Sample sample;
        sample.expected.resize(kClassNames.size());
        for (double& label : sample.expected) {
            if (!(input >> label)) {
                throw std::runtime_error("Input sample has no class label: " + filename);
            }
        }

        double pixel = 0.0;
        while (input >> pixel) {
            sample.pixels.push_back(pixel);
        }
        if (sample.pixels.size() != expected_pixels) {
            throw std::runtime_error("Input sample contains " + std::to_string(sample.pixels.size()) +
                                     " pixels; expected " + std::to_string(expected_pixels));
        }
        return sample;
    }
};

struct WorkItem {
    std::size_t layer = 0;
    std::size_t neuron = 0;
    Vector inputs;
};

struct ResultItem {
    std::size_t neuron = 0;
    double value = 0.0;
};

std::ostream& operator<<(std::ostream& output, const WorkItem& item) {
    return output << "work(layer=" << item.layer << ", neuron=" << item.neuron << ')';
}

std::ostream& operator<<(std::ostream& output, const ResultItem& item) {
    return output << "result(neuron=" << item.neuron << ", value=" << item.value << ')';
}

SC_MODULE(ProcessingElement) {
    sc_core::sc_in<bool> clock{"clock"};
    sc_core::sc_fifo_in<WorkItem> job_in{"job_in"};
    sc_core::sc_fifo_out<ResultItem> result_out{"result_out"};

    SC_HAS_PROCESS(ProcessingElement);

    ProcessingElement(sc_core::sc_module_name name, const NetworkModel& model, int id)
        : sc_core::sc_module(name), model_(model), id_(id) {
        SC_THREAD(run);
        sensitive << clock.pos();
    }

private:
    void run() {
        while (true) {
            const WorkItem item = job_in.read();
            const Vector& weights = model_.layer_weights(item.layer).at(item.neuron);
            double accumulator = 0.0;

            for (std::size_t index = 0; index < weights.size(); ++index) {
                accumulator += item.inputs.at(index) * weights.at(index);
                wait();  // Model one multiply-accumulate per clock cycle.
            }

            result_out.write({item.neuron, sigmoid(accumulator)});
        }
    }

    const NetworkModel& model_;
    [[maybe_unused]] int id_;
};

SC_MODULE(NeuralProcessor) {
    sc_core::sc_in<bool> clock{"clock"};
    sc_core::sc_out<bool> busy{"busy"};
    sc_core::sc_out<unsigned int> current_layer{"current_layer"};
    sc_core::sc_out<unsigned int> layer_neurons{"layer_neurons"};
    sc_core::sc_out<unsigned int> completed_neurons{"completed_neurons"};

    SC_HAS_PROCESS(NeuralProcessor);

    NeuralProcessor(sc_core::sc_module_name name, NetworkModel model, Vector input,
                    std::size_t processing_elements)
        : sc_core::sc_module(name), model_(std::move(model)), input_(std::move(input)),
          processing_elements_(processing_elements) {
        if (processing_elements_ == 0) {
            throw std::invalid_argument("At least one processing element is required");
        }
        if (input_.size() != model_.input_size()) {
            throw std::invalid_argument("Input size does not match the model");
        }

        busy.initialize(false);
        current_layer.initialize(0);
        layer_neurons.initialize(0);
        completed_neurons.initialize(0);

        const int queue_depth = static_cast<int>(std::max(model_.hidden_size(), model_.output_size()));
        for (std::size_t id = 0; id < processing_elements_; ++id) {
            const std::string suffix = std::to_string(id);
            jobs_.push_back(std::make_unique<sc_core::sc_fifo<WorkItem>>(
                ("jobs_" + suffix).c_str(), queue_depth));
            results_.push_back(std::make_unique<sc_core::sc_fifo<ResultItem>>(
                ("results_" + suffix).c_str(), queue_depth));
            workers_.push_back(std::make_unique<ProcessingElement>(
                ("pe_" + suffix).c_str(), model_, static_cast<int>(id)));
            workers_.back()->clock(clock);
            workers_.back()->job_in(*jobs_.back());
            workers_.back()->result_out(*results_.back());
        }

        SC_THREAD(run);
        SC_METHOD(stop_simulation);
        sensitive << finish_event_;
        dont_initialize();
    }

private:
    Vector execute_layer(std::size_t layer, const Vector& inputs) {
        const std::size_t neuron_count = model_.layer_weights(layer).size();
        Vector outputs(neuron_count);
        current_layer.write(static_cast<unsigned int>(layer));
        layer_neurons.write(static_cast<unsigned int>(neuron_count));
        completed_neurons.write(0);

        for (std::size_t neuron = 0; neuron < neuron_count; ++neuron) {
            const std::size_t pe = neuron % processing_elements_;
            jobs_.at(pe)->write({layer, neuron, inputs});
        }

        std::size_t completed = 0;
        for (std::size_t pe = 0; pe < processing_elements_; ++pe) {
            for (std::size_t neuron = pe; neuron < neuron_count; neuron += processing_elements_) {
                const ResultItem result = results_.at(pe)->read();
                outputs.at(result.neuron) = result.value;
                completed_neurons.write(static_cast<unsigned int>(++completed));
            }
        }
        return outputs;
    }

    void run() {
        busy.write(true);
        Vector activations = input_;
        for (std::size_t layer = 0; layer <= model_.hidden_layers(); ++layer) {
            activations = execute_layer(layer, activations);
        }

        const auto predicted = static_cast<std::size_t>(
            std::distance(activations.begin(), std::max_element(activations.begin(), activations.end())));

        std::cout << "\nSimulation complete at " << sc_core::sc_time_stamp() << "\n";
        std::cout << "Topology: " << model_.input_size() << " inputs -> " << model_.hidden_size()
                  << " hidden x " << model_.hidden_layers() << " -> " << model_.output_size()
                  << " outputs\n";
        std::cout << "Processing elements: " << processing_elements_ << "\nScores:";
        std::cout << std::fixed << std::setprecision(6);
        for (std::size_t index = 0; index < activations.size(); ++index) {
            std::cout << " " << kClassNames.at(index) << "=" << activations.at(index);
        }
        std::cout << "\nMAC operations: " << model_.mac_operations() << "\n";
        const auto cycles = static_cast<unsigned long long>(
            sc_core::sc_time_stamp().value() / sc_core::sc_time(10, sc_core::SC_NS).value());
        std::cout << "Simulated clock cycles: " << cycles << "\n";
        std::cout << "Prediction: " << kClassNames.at(predicted) << "\n";
        busy.write(false);
        // Advance by 1 ps so a VCD tracer records the final idle transition.
        finish_event_.notify(sc_core::sc_time(1, sc_core::SC_PS));
    }

    void stop_simulation() {
        sc_core::sc_stop();
    }

    NetworkModel model_;
    Vector input_;
    std::size_t processing_elements_;
    std::vector<std::unique_ptr<sc_core::sc_fifo<WorkItem>>> jobs_;
    std::vector<std::unique_ptr<sc_core::sc_fifo<ResultItem>>> results_;
    std::vector<std::unique_ptr<ProcessingElement>> workers_;
    sc_core::sc_event finish_event_;
};

struct Options {
    std::string weights = "data/weights_14_1.weights";
    std::string input = "data/sample-circle.txt";
    std::string trace_prefix;
    bool show_help = false;
};

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--help" || argument == "-h") {
            options.show_help = true;
        } else if ((argument == "--weights" || argument == "--input" || argument == "--trace") &&
                   index + 1 < argc) {
            const std::string value = argv[++index];
            if (argument == "--weights") {
                options.weights = value;
            } else if (argument == "--input") {
                options.input = value;
            } else {
                options.trace_prefix = value;
            }
        } else {
            throw std::invalid_argument("Unknown or incomplete option: " + argument);
        }
    }
    return options;
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [--weights FILE] [--input FILE] [--trace PREFIX]\n\n"
              << "Simulates a data-parallel feed-forward neural processor.\n"
              << "Run from the repository root to use the bundled model and sample.\n"
              << "--trace PREFIX writes PREFIX.vcd for a waveform viewer.\n";
}

}  // namespace

int sc_main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.show_help) {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        }

        if (kPeCount <= 0) {
            throw std::invalid_argument("NPU_PE_COUNT must be greater than zero");
        }

        NetworkModel model = NetworkModel::load(options.weights);
        const Sample sample = Sample::load(options.input, model.input_size());

        const auto expected = static_cast<std::size_t>(
            std::distance(sample.expected.begin(),
                          std::max_element(sample.expected.begin(), sample.expected.end())));
        std::cout << "Expected class from sample: " << kClassNames.at(expected) << "\n";

        sc_core::sc_clock clock("clock", sc_core::sc_time(10, sc_core::SC_NS));
        sc_core::sc_signal<bool> busy_signal;
        sc_core::sc_signal<unsigned int> current_layer_signal;
        sc_core::sc_signal<unsigned int> layer_neurons_signal;
        sc_core::sc_signal<unsigned int> completed_neurons_signal;
        NeuralProcessor accelerator("accelerator", std::move(model), sample.pixels,
                                    static_cast<std::size_t>(kPeCount));
        accelerator.clock(clock);
        accelerator.busy(busy_signal);
        accelerator.current_layer(current_layer_signal);
        accelerator.layer_neurons(layer_neurons_signal);
        accelerator.completed_neurons(completed_neurons_signal);

        sc_core::sc_trace_file* trace_file = nullptr;
        if (!options.trace_prefix.empty()) {
            trace_file = sc_core::sc_create_vcd_trace_file(options.trace_prefix.c_str());
            sc_core::sc_trace(trace_file, clock, "clock");
            sc_core::sc_trace(trace_file, busy_signal, "busy");
            sc_core::sc_trace(trace_file, current_layer_signal, "current_layer");
            sc_core::sc_trace(trace_file, layer_neurons_signal, "layer_neurons");
            sc_core::sc_trace(trace_file, completed_neurons_signal, "completed_neurons");
        }
        sc_core::sc_start();
        if (trace_file != nullptr) {
            sc_core::sc_close_vcd_trace_file(trace_file);
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
