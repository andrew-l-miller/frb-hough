# Install Simpulse and run your first simulated FRB

This guide is for students who are new to FRB-Hough, Python environments
and compiling software. You do not need telescope data for this tutorial.

[Simpulse](https://github.com/kmsmith137/simpulse) is a radio pulse simulation
library. FRB-Hough generates ideal detector noise; Simpulse generates the
expected dispersed pulse intensity, including intrachannel dispersion
smearing and optional scattering. PyHough then searches the injected data.

These instructions use a separate Conda environment on macOS or Linux.
The Simpulse Python extension is built from its original C++/Cython source
and linked against FFTW (a library for fast Fourier transforms). It is not
distributed as a standard installable package on PyPI.

## 1. Open a terminal

On macOS, open the Terminal application. On Linux, open a terminal.
If you use VS Code, you can also open **Terminal → New Terminal**.

You will need Git, Conda (for example, Miniforge or Miniconda), and a
C++ compiler. To check what is installed, enter:

~~~bash
git --version
conda --version
c++ --version
~~~

If Conda is missing, install it using the
[official Conda installation guide](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html),
then reopen your terminal. On macOS, if the C++ compiler is missing, run
the following and follow the installer:

~~~bash
xcode-select --install
~~~

On Debian/Ubuntu Linux, a missing compiler can be installed with
sudo apt install build-essential, or ask your system administrator if
you do not have administrator privileges. Use your institution's compiler
module on a shared cluster.

All commands below are terminal commands, not Python notebook cells.
Do not copy a terminal prompt (such as a dollar sign or the environment name).

## 2. Create a Python environment

An environment keeps the libraries for this project separate from those
used by other projects. If you already have a working frb-hough
Conda environment, just activate it and skip the creation command.

For a new environment:

~~~bash
conda create -n frb-hough python=3.12 -y
conda activate frb-hough
~~~

For an existing environment, only run:

~~~bash
conda activate frb-hough
~~~

Check that Python belongs to this environment:

~~~bash
python --version
python -c "import sys; print(sys.executable)"
~~~

The printed executable path should contain the environment name, frb-hough.
Keep this environment active throughout the installation.

## 3. Download FRB-Hough and install it

Choose a directory where you want to keep your research software. From
that directory, run:

~~~bash
git clone https://github.com/andrew-l-miller/frb-hough.git
cd frb-hough
~~~

If you already cloned the repository, navigate to your existing checkout
instead of cloning it again. You should be on a revision that contains
the simulation tutorial and the modules in src/frb_hough/.

Install FRB-Hough and the tools needed to run the tests and notebooks:

~~~bash
conda install --freeze-installed numba llvmlite -y
python -m pip install --only-binary=llvmlite -e '.[test]'
python -m pip install jupyter ipykernel
~~~

The -e option installs the checkout in editable mode, so Python uses the
code in that directory. The test extra installs the test dependencies.
Installing Numba and llvmlite through Conda first avoids trying to compile
LLVM from source, which can be particularly difficult on older Macs.

Check that the simulation module imports:

~~~bash
python -c "from frb_hough import simulation; print(simulation.__file__)"
~~~

## 4. Install the Simpulse build dependencies

Stay in the same frb-hough Conda environment.

~~~bash
conda install --freeze-installed fftw -y
python -m pip install cython setuptools wheel
~~~

FFTW supplies the native FFT library. Cython translates the Python
interface into C++ code, and setuptools and wheel handle the Python
extension build and installation.

Check that the dependencies are available:

~~~bash
python -c "import numpy, Cython; print(numpy.__version__, Cython.__version__)"
~~~

## 5. Download Simpulse

From the FRB-Hough repository directory, go one level up and clone the
original Simpulse repository beside it:

~~~bash
cd ..
git clone https://github.com/kmsmith137/simpulse.git
cd simpulse
~~~

If you already have a copy, enter that directory instead. The two
repositories should be siblings, not one inside the other:

~~~text
your-research-directory/
    frb-hough/
    simpulse/
~~~

For reproducibility, record the Simpulse revision:

~~~bash
git rev-parse HEAD
~~~

## 6. Build and install the Simpulse Python extension

The original Simpulse repository uses a Makefile. Here we provide a small
local setuptools build script that compiles the original sources and uses
the FFTW library from your active Conda environment. This avoids needing
to hard-code a path specific to somebody else's computer.

**Run the following in the simpulse repository, not in frb-hough.**
Copy the entire block, including the first and last lines. It creates
a file called setup.py in the Simpulse checkout. If you already made this
file previously, inspect or back it up before replacing it.

~~~bash
cat > setup.py <<'PY'
import sys
import numpy as np
from pathlib import Path
from setuptools import setup, Extension
from Cython.Build import cythonize

prefix = Path(sys.prefix)

extension = Extension(
    "simpulse",
    sources=[
        "cython/simpulse.pyx",
        "single_pulse.cpp",
        "constant_acceleration_phase_model.cpp",
        "von_mises_profile.cpp",
    ],
    include_dirs=[
        ".",
        "cython",
        np.get_include(),
        str(prefix / "include"),
    ],
    library_dirs=[str(prefix / "lib")],
    runtime_library_dirs=[str(prefix / "lib")],
    libraries=["fftw3"],
    language="c++",
    extra_compile_args=["-std=c++11", "-O3"],
)

setup(
    name="simpulse",
    version="0.0.0",
    packages=[],
    ext_modules=cythonize(
        [extension],
        language_level=3,
        include_path=["cython"],
    ),
)
PY
~~~

The version number above is a local packaging label, not an upstream
Simpulse release number. No upstream source files need to be edited.

Now build and install the extension into your active environment:

~~~bash
python -m pip install --no-build-isolation --no-deps .
~~~

The flags tell pip to use the build tools and NumPy already installed
in your environment, rather than create a separate build environment
or change other dependencies. The final dot means the current directory.

This step may take a few minutes. Compiler warnings alone do not
necessarily mean the build failed; look for an error or a successful
installation message at the end.

This build recipe follows the upstream source and build requirements.
The complete native Cython installation has not yet been verified here
on every supported operating system and compiler.

## 7. Verify Simpulse

Run:

~~~bash
python -c "import simpulse; print(simpulse.__file__); print(simpulse.single_pulse)"
~~~

The first line should point to a compiled extension in your frb-hough
environment. The second should identify the single_pulse class.
A successful import means the extension can find its required libraries.

You can go one step further and generate a real pulse:

~~~bash
python - <<'PY'
import numpy as np
import simpulse

model = simpulse.single_pulse(
    nt=1024, nfreq=16,
    freq_lo_MHz=1390., freq_hi_MHz=1410.,
    dm=300., sm=0.,
    intrinsic_width=1e-4,
    fluence=1., spectral_index=0.,
    undispersed_arrival_time=0.,
)

start, end = model.get_endpoints()
data = np.zeros((16, 256), dtype=np.float64)
model.add_to_timestream(data, start, end)

assert np.isfinite(data).all()
assert np.max(data) > 0
print("Pulse successfully simulated:", data.shape)
PY
~~~

Expected output: Pulse successfully simulated: (16, 256).

## 8. Run the FRB-Hough tests

Return to the FRB-Hough repository:

~~~bash
cd ../frb-hough
python -m pytest -q tests/test_simulation.py
~~~

The expected result for the current suite, after the numerical tolerance
fix, is 10 passed, with no Simpulse-specific tests skipped. If Simpulse
is missing, the Simpulse-specific tests may be skipped instead.
A skipped test does not confirm that the Simpulse backend works.

## 9. Open the simulation notebook

Register the Conda environment as a Jupyter kernel:

~~~bash
python -m ipykernel install --user --name frb-hough --display-name "Python (frb-hough)"
~~~

Launch Jupyter from the FRB-Hough repository:

~~~bash
jupyter notebook
~~~

Your web browser should open Jupyter. Navigate to
[tutorials/simulate_and_recover_frb.ipynb](../tutorials/simulate_and_recover_frb.ipynb)
and select the kernel named **Python (frb-hough)**. In VS Code, open the
same notebook and select this kernel using the kernel picker.

The notebook should use:

~~~python
backend = "simpulse"
~~~

Choose **Run All**. It will create ideal Gaussian detector noise, examine
its statistics, select a chirp-limited FFT grid, add a simulated FRB,
perform the Hough search and compare the recovered candidate with the
injected truth.

No .fil file, Zenodo transfer or telescope observation is required.
You only need to install the libraries once for this environment.

The explicit alternative backend = "reference" is useful for testing
without Simpulse, but it is an independent Gaussian pulse model with
no scattering. It is not the Simpulse backend.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| conda: command not found | Install Conda and reopen your terminal. |
| c++: command not found | Install a C++ compiler (see step 1). |
| fftw3.h: file not found | Check that FFTW is installed in the active Conda environment. |
| Library not loaded / libfftw3 not found | Confirm that you activated the same environment used to build Simpulse. Rebuild there if necessary. |
| No module named simpulse | Run step 6 from the Simpulse checkout, then check the Python path in step 7. |
| Import works in the terminal but not the notebook | Select the Python (frb-hough) kernel, then restart that kernel. |
| No space left on device | Check available disk space with df -h . and free space before repeating the installation. |
| Installation attempts to build llvmlite from source | Install Numba and llvmlite from Conda and use the binary-only llvmlite pip option in step 3. |

If you encounter another problem, keep the full error output, operating
system, Python version, and Simpulse Git revision. This makes the issue
much easier to reproduce.

## Next steps

Read [Simulation conventions and sensitivity studies](simulation.md) to
understand which effects are included in the detector model and which
are not. Successful recovery of one loud injected FRB is a smoke test,
not yet a calibrated telescope sensitivity measurement.
