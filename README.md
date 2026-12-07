# Adhesive Parameter Estimation on Gastropod Locomotion

**MAE 278 Project** · Joshua Perkins, Kyra Alexa Ruiz · UC Davis

## Purpose

The SnailBot is a snail-inspired robot that uses a corkscrew-driven travelling wave on a soft foot to stick to surfaces. The wave seals off pockets under the foot and pushes fluid out, creating suction.

The pressure under the foot cannot be measured directly, but the adhesion force can. This project uses an **extended Kalman filter (EKF)** to estimate the hidden pocket pressure and volume from adhesion force measured with a tension tester.

## Contents

| File / folder | Description |
| --- | --- |
| `ekf_estimator.py` | Main EKF estimator. Reads the tension-test data, splits it into regions (at rest, motor on, motor off), runs the estimators and saves the figures. |
| `raw.xlsx` | Tension-test data: time [min] and adhesion force [N]. |
| `ekf_plots/` | Figures produced by `ekf_estimator.py`. |
| `slugWaves.py` | Animation of the travelling wave on the foot, showing fluid carried forward in the pockets and pushed out at the front. |
| `slug_wave.gif` | Animation produced by `slugWaves.py`. |
| `slugPressure.py` | Pocket pressure and adhesion model of the foot (wave pumping, sealed pockets, leak). |
| `pressure_graph.gif` | Animation produced by `slugPressure.py`. |
| `MAE278 Project Proposal.pdf` | Project proposal. |

## Requirements

Python 3 with:

```
pip install numpy scipy matplotlib openpyxl pillow
```

## Usage

Run the estimator (it finds the `.xlsx` file in the same folder automatically):

```
python ekf_estimator.py
```

The robot dimensions and leak time constant are set in the `GEOM` block near the top of the file; the motor speed is set by `N_MOTOR` (39.1 RPM).

Run the animations:

```
python slugWaves.py --save
python slugPressure.py --save
```

## Acknowledgements

Based on the research of Kyra Alexa Ruiz and Dr. Wenzhong Yan. AI was used to assist in developing the code for the estimator and plots, along with the contents of this README file, which was verified by the authors.
