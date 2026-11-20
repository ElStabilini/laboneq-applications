# How-to Guides - OpenQASM in LabOne Q

In the following notebooks, you'll learn how LabOne Q's [OpenQASM 3](https://openqasm.com/) integration lets you run programs that other packages export, such as [Qiskit](https://www.ibm.com/quantum/qiskit/), in your experiments. The transpiler supports a subset of OpenQASM 3; for example, it doesn't support gate definitions, and the only include it supports is `stdgates.inc`. These packages are not dependencies of LabOne Q; install the ones you use. For a first look at running Qiskit circuits in LabOne Q, see the [OpenQASM overview](../../../../core/functionality_and_concepts/08_openqasm/concepts/index.md). Depending on your specific use case and architecture, you will likely wish to modify these experiments and adapt them to your own workflow. Please get in touch at <info@zhinst.com> and we will be happy to discuss your application.

## VQE with Qiskit in LabOne Q

In this [notebook](01_VQE_Qiskit.ipynb) you'll get a demonstration of first steps that you can use to perform a Variational Quantum Eigensolver (VQE) experiment with LabOne Q. Here, Qiskit is used as a convenient way to prepare the parameterized ansatz circuit, which is then converted to OpenQASM and imported and executed in LabOne Q.

## One- and Two-Qubit RB with Qiskit in LabOne Q

In this [notebook](02_RandomizedBenchmarking_from_Qiskit.ipynb), you'll generate one- and two-qubit randomized benchmarking sequences with Qiskit, export them to OpenQASM, and run them in LabOne Q as one experiment on tunable transmons with a CZ gate. The notebook also runs the randomized benchmarking experiment of the Applications Library, which does not need Qiskit.
