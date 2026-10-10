# Discriminative Decision VLA (CSCI 5551)

Improving Vision-Language-Action Models for 6-DOF Robotic Arms.

## Environment Setup

### 1. Clone the repository
```bash
git clone https://github.com/YashPanchal1012/discriminative-decision-vla.git
cd discriminative-decision-vla
```

### 2. Create and activate Conda environment
```bash
conda create -n vla python=3.10 -y
conda activate vla
```

### 3. Install compatible MuJoCo & Robosuite (editable source)
```bash
pip install "mujoco>=3.3.0,<3.10"
pip install -e ./robosuite
```

### 4. Run verification test
```bash
cd src
python test.py
```
