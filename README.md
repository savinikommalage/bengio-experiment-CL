# Shape Curriculum Learning Project

This project implements a simple curriculum-learning pipeline using PyTorch.  
You can train two model types (**perceptron** or **3-layer MLP**) on the Shapes dataset and compare different curriculum regimes.

---

## 📁 Project Structure (Important Files)

```
shape_curriculum_project/
│
├── main.py               # Entry point to run training
├── config.py             # All experiment settings
├── models/               # Perceptron + MLP implementations
├── utils/                # Dataloaders, plotting, logging
├── requirements.txt      # Required Python packages
└── outputs/              # Training results saved here
```

---

## ⚙️ Requirements

Install these manually OR through `requirements.txt`:

- torch  
- torchvision  
- matplotlib  
- numpy  

---

## 🚀 Setup Instructions

### 1️⃣ Navigate to the project folder
```bash
cd /path/to/shape_curriculum_project
```

### 2️⃣ Create a virtual environment
```bash
python -m venv .venv
```

### 3️⃣ Activate the environment  
**Windows**
```bash
.venv\Scripts\activate
```
**Mac/Linux**
```bash
source .venv/bin/activate
```

### 4️⃣ Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🛠️ Configure the Experiment

Open **config.py** and set your options:

- `data_root` → path to your dataset folder  
- `model_type` → `"perceptron"` or `"mlp3"`  
- `optimizer` → `"adam"` or `"sgd"`  
- `learning_rate`  
- `hidden_size`  
- `num_hidden_layers`  
- `regime` → `"baseline"`, `"curriculum"`, `"anti_curriculum"`  
- `seed`  
- `num_epochs`

---

## ▶️ Run the Training

To start training:

```bash
python main.py
```

That’s it. No extra arguments needed — everything is pulled from **config.py**.

---

## 📊 Output Files

After running, results will appear in:

```
outputs/
  perceptron_baseline_lr0.001_hs512_nh3_seed1732487312_20251125_112233/
      loss_curves.png
      accuracy_curves.png
      log_20251125_112233.txt
```

**You will get:**
- `loss_curves.png` → training & validation loss  
- `accuracy_curves.png` → training & validation accuracy  
- `log_*.txt` → full training logs (epoch-wise)

---

## 📝 Notes

- Modify **config.py** to run different experiments.
- Each experiment creates a new timestamped folder under `outputs/`.
- If dataset is missing, the code will attempt to generate shapes automatically (if implemented).

---

## ✨ Citation / Credit (optional)

If you use this in academic work, cite the curriculum learning survey and original CL paper.

```
Bengio et al. "Curriculum Learning" (ICML, 2009)
Hacohen & Weinshall, "On the Power of Curriculum Learning" (ICML, 2019)
```

---
