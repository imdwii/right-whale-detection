# Right Whale Detection

By Dwight Paniagua and Joseph Perez

A repository for our final project in **EGR 444: Advanced AI/ML for Engineering Applications** at the University of Rhode Island.

## Setup

### Run locally

Use **Python 3.12**. Save the project wherever you prefer on your machine, then open a terminal in that folder.

#### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

#### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Run sweep
Run the command below with with .yaml file with the info of the model and sweep you want to run 

``` bash
python run_sweep.py --config sweep.yaml
```
