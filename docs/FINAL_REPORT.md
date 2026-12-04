# Fully connected int8 layer on an FPGA — final report

**Topic:** C2 · **Authors:** Jakub Wiącek, Tomasz Gawęcki · **AGH, Electronics**

## 1. Goal

We built, in MyHDL, a hardware version of the last layer of a ready-made MNIST digit classifier. The weights, biases and scales come from the ONNX MNIST-12-int8 model, with no training on our side. The layer takes 256 8-bit features of an image and returns 10 8-bit scores, one per digit 0–9. Products are added up in a 32-bit accumulator and the sum is scaled back to 8 bits.

The earlier layers of the network, which turn a 28 × 28 image into 256 features, run on the host, and the host also picks the largest of the 10 scores. The main requirement was a **bit-for-bit match** with the model. We compared the cycle count and FPGA resources of three versions.

## 2. Design

### 2.1 How the circuit works

The circuit receives the 256 features one byte at a time through a `valid` / `ready` handshake and stores them in an input buffer. Then, for each digit, it:

1. performs 256 multiply-and-add steps, one per clock cycle,
2. scales the 32-bit sum back to 8 bits,
3. adds the bias of that digit and scales to 8 bits again,
4. sends one result byte.

The weights (2560 values) are in a ROM, and both the ROM and the input buffer are placed in BRAM. To match the model exactly, the circuit repeats the model's order of operations and its rounding, not just the formula `result[j] = Σ x[i] · w[i][j] + bias[j]`.

### 2.2 Cycle count

| Step | Cycles |
|---|---:|
| Load 256 features | 256 (once per image) |
| Multiply-and-add over 256 features (incl. memory read delay) | 257 |
| Scale the sum to 8 bits | 1 |
| Add bias and scale again | 1 |
| Send results | 1 byte per cycle |

### 2.3 Three versions

The versions differ in how many MAC units work at the same time. Each unit computes a different digit, so the weights of several digits are packed into one wider memory word.

| Version | MAC units | Rounds per image | Weight memory word | Cycles per image |
|---|---:|---:|---|---:|
| P=1 | 1 | 10 | two 8-bit banks | 256 + 2600 = **2856** |
| P=2 | 2 | 5 | 16 bits (2 weights) | 256 + 1305 = **1561** |
| P=5 | 5 | 2 | 40 bits (5 weights) | 256 + 528 = **784** |

## 3. Verification

| Test | Range | Result |
|---|---|---|
| Python reference vs ONNX int8 model | all 10,000 MNIST test images | 100,000 / 100,000 bytes match |
| MyHDL simulation vs reference | 11 real images, P=1, P=2, P=5 | 11 / 11 match |
| Generated Verilog vs reference | zero, maximum and random inputs, P=1, P=2, P=5 | all match |

Every test compares all 10 output bytes, not only the recognised digit. The Verilog tests also check that the output waits correctly when the receiver is not ready.

| Model | Accuracy on the test set |
|---|---:|
| Full float model | 98.90% |
| Full int8 model | 98.92% |

## 4. Results

All versions were synthesized and implemented in Vivado 2024.1 for the `xc7z020clg400-1` device.

### 4.1 Resources after synthesis

| Version | LUTs | FFs | DSPs | BRAM |
|---|---:|---:|---:|---|
| P=1 | 1053 | 72 | 5 | 3 × RAMB18E1 |
| P=2 | 2069 | 121 | 10 | 1 × RAMB36E1 + 1 × RAMB18E1 |
| P=5 | 4908 | 278 | 25 | 3 × RAMB18E1 |

### 4.2 Timing and throughput

A positive slack means the circuit finishes its work within one clock cycle.

| Version | Slack at 40 ns (25 MHz) | Slack at 45 ns (22.2 MHz) | Images per second at 22.2 MHz |
|---|---:|---:|---:|
| P=1 | +0.19 ns, met | +2.11 ns, met | 7,781 |
| P=2 | −1.87 ns, not met | +0.43 ns, met | 14,236 |
| P=5 | −1.74 ns, not met | +0.86 ns, met | 28,344 |

Throughput is theoretical, for the block alone, without reset or data transfer from the host.

### 4.3 Speed versus resources

| Version | Overall speed-up | Compute speed-up | LUT increase | DSP increase |
|---|---:|---:|---:|---:|
| P=1 | 1.00× | 1.00× | 1.00× | 1× |
| P=2 | 1.83× | 1.99× | 1.96× | 2× |
| P=5 | 3.64× | 4.92× | 4.66× | 5× |

- The compute part speeds up almost exactly in proportion to the number of MAC units.
- The whole image speeds up less, because loading the 256 features always takes 256 cycles. With P=5 this is already a third of the total time.
- The parallel versions need a slower clock (22.2 instead of 25 MHz), which takes away part of their gain.
- P=1 uses resources most efficiently, while P=5 gives the highest throughput.

## 5. Problems and solutions

| Problem | Cause | Solution | Effect |
|---|---|---|---|
| Image 4951 gave 77 instead of 76 | the model rounds an intermediate value as a 32-bit float; our first version rounded differently | repeated that rounding with integer arithmetic | full match on all 10,000 images |
| Weight memory built from LUTs instead of BRAM | Vivado did not recognise the original memory description | split the memory into two banks loaded from files (`$readmemh`) | weights and input buffer in BRAM |
| A long signal path limited the clock | scaling and bias addition in one path | added a register between them, with no extra cycles | about 13 ns more slack at 40 ns |

## 6. Limitations

- The generated Verilog was tested on zero, maximum and random inputs, and the MyHDL simulation on 11 real images, not on all 10,000.
- Timing applies to the block alone, not to a complete system on a board, and the circuit was not run on a physical board.

## 7. Conclusions

1. All three versions of the 256 → 10 int8 layer match the ONNX model bit for bit in every test we ran.
2. The exact match required repeating the model's order of operations and rounding, not only its formula.
3. More MAC units cut the compute time almost proportionally, but the fixed loading time and slower clock limit the overall gain.
4. The choice of version depends on the priority: P=1 for the fewest resources, P=5 for 3.6× more throughput.
