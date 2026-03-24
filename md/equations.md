# Ground Truth: Continuous Model for Collective Cancer Invasion

[cite_start]**Description:** A system of coupled, non-linear PDEs simulating collective cancer invasion by capturing the density evolution of leader ($\rho$) and follower ($f$) cancer cells[cite: 4]. [cite_start]The model incorporates diffusion, chemotaxis, and cell-cell adhesion[cite: 4].

## 1. 1D Dimensionless Model

### 1.1. Domains and State Variables
* [cite_start]**Spatial Domain**: $x \in [0, 1]$[cite: 34, 115].
* [cite_start]**Temporal Domain**: $t \ge 0$[cite: 34].
* [cite_start]**State Variables**: Leader density $\rho(x,t)$, Follower density $f(x,t)$[cite: 34].
* [cite_start]**Simplification**: Assumes $\kappa_l = \kappa_f$, resulting in $\alpha = a$[cite: 103].

### 1.2. Governing Equations (PDEs)
* **Leader PDE**: 
  [cite_start]$$a\frac{\partial\rho}{\partial t}=\frac{\partial}{\partial x}\left[(\delta-\gamma\rho)\frac{\partial\rho}{\partial x}\right]-\frac{\partial}{\partial x}\left[\rho\frac{\partial f}{\partial x}\right]-\eta\frac{\partial\rho}{\partial x}$$ [cite: 104]
* **Follower PDE**: 
  [cite_start]$$a\frac{\partial f}{\partial t}=\frac{\partial}{\partial x}\left[(d-gf)\frac{\partial f}{\partial x}\right]-\frac{\partial}{\partial x}\left[f\frac{\partial\rho}{\partial x}\right]$$ [cite: 106]

### 1.3. Initial Conditions (ICs)
* [cite_start]**Leader IC**: $\rho(x,0)=0.1\left(1-\tanh\left(\frac{x-0.1}{0.01}\right)\right)$ [cite: 108]
* [cite_start]**Follower IC**: $f(x,0)=0.4\left(1-\tanh\left(\frac{x-0.1}{0.01}\right)\right)$ [cite: 108]

### 1.4. Boundary Conditions (BCs)
* **Left Boundary ($x=0$) - No-flux**:
  * [cite_start]Leader: $\left[(\delta-\gamma\rho)\frac{\partial\rho}{\partial x}-\rho\frac{\partial f}{\partial x}-\eta\rho\right]\Big|_{x=0}=0$ [cite: 111]
  * [cite_start]Follower: $\left[(d-gf)\frac{\partial f}{\partial x}-f\frac{\partial\rho}{\partial x}\right]\Big|_{x=0}=0$ [cite: 113]
* **Right Boundary ($x=1$) - Far-field Dirichlet**:
  * [cite_start]Leader: $\rho|_{x=1}=0$ [cite: 115]
  * [cite_start]Follower: $f|_{x=1}=0$ [cite: 115]

---

## 2. 2D Dimensionless Model

### 2.1. Domains and State Variables
* [cite_start]**Spatial Domain**: $x \in [0, 1]$, $y \in [0, 1]$[cite: 278, 286].
* [cite_start]**Temporal Domain**: $t \ge 0$[cite: 232].
* [cite_start]**State Variables**: Leader density $\rho(x,y,t)$, Follower density $f(x,y,t)$[cite: 244].
* [cite_start]**Simplification**: Assumes zero chemical gradient in the x-direction ($\eta_x = 0$)[cite: 299].

### 2.2. Governing Equations (PDEs)
* **Leader PDE**: 
  [cite_start]$$\alpha\frac{\partial\rho}{\partial t}=\frac{\partial}{\partial x}\left[(\delta-\gamma\rho)\frac{\partial\rho}{\partial x}-\rho\frac{\partial f}{\partial x}\right]+\frac{\partial}{\partial y}\left[(\delta-\gamma\rho)\frac{\partial\rho}{\partial y}-\rho\frac{\partial f}{\partial y}-\eta_{y}\rho\right]$$ [cite: 300]
* **Follower PDE**: 
  [cite_start]$$a\frac{\partial f}{\partial t}=\frac{\partial}{\partial x}\left[(d-gf)\frac{\partial f}{\partial x}-f\frac{\partial\rho}{\partial x}\right]+\frac{\partial}{\partial y}\left[(d-gf)\frac{\partial f}{\partial y}-f\frac{\partial\rho}{\partial y}\right]$$ [cite: 302]

### 2.3. Initial Conditions (ICs)
* [cite_start]**Leader IC**: $\rho(x,y,0)=0.1\left(1-\tanh\left(\frac{y-0.1}{0.05}\right)\right)$ [cite: 304]
* [cite_start]**Follower IC**: $f(x,y,0)=0.4\left(1-\tanh\left(\frac{y-0.1}{0.05}\right)\right)$ [cite: 304]

### 2.4. Boundary Conditions (BCs)
* **Left & Right Boundaries ($x=0, x=1$) - Periodic**:
  * [cite_start]Leader Density: $\rho(0,y,t)=\rho(1,y,t)$ [cite: 305]
  * [cite_start]Follower Density: $f(0,y,t)=f(1,y,t)$ [cite: 305]
  * [cite_start]Leader Flux: $\frac{\partial\rho}{\partial x}(0,y,t)=\frac{\partial\rho}{\partial x}(1,y,t)$ [cite: 306]
  * [cite_start]Follower Flux: $\frac{\partial f}{\partial x}(0,y,t)=\frac{\partial f}{\partial x}(1,y,t)$ [cite: 306]
* **Bottom Boundary ($y=0$) - No-flux**:
  * [cite_start]Leader: $\left[(\delta-\gamma\rho)\frac{\partial\rho}{\partial y}-\rho\frac{\partial f}{\partial y}-\eta_{y}\rho\right]\Big|_{y=0}=0$ [cite: 307]
  * [cite_start]Follower: $\left[(d-gf)\frac{\partial f}{\partial y}-f\frac{\partial\rho}{\partial y}\right]\Big|_{y=0}=0$ [cite: 307]
* **Top Boundary ($y=1$) - Far-field Dirichlet**:
  * [cite_start]Leader: $\rho(x,1,t)=0$ [cite: 314]
  * [cite_start]Follower: $f(x,1,t)=0$ [cite: 314]

---

## 3. Dimensionless Parameter Mappings

[cite_start]These definitions govern the physical constants scaled into the dimensionless system for both 1D and 2D models[cite: 289, 290]:

* **Time Scale Factors**:
  * [cite_start]$\alpha := \frac{L^{2}}{T\kappa_{l}\alpha_{fl}\rho_{typ}}$ [cite: 289]
  * [cite_start]$a := \frac{L^{2}}{T\kappa_{f}\alpha_{fl}\rho_{typ}}$ [cite: 289]
* **Diffusion Ratios**:
  * [cite_start]$\delta := \frac{D_{l}}{\kappa_{l}\alpha_{fl}\rho_{typ}}$ [cite: 289]
  * [cite_start]$d := \frac{D_{f}}{\kappa_{f}\alpha_{fl}\rho_{typ}}$ [cite: 289]
* **Adhesion Ratios**:
  * [cite_start]$\gamma := \frac{2\alpha_{l}}{\alpha_{fl}}$ [cite: 290]
  * [cite_start]$g := \frac{2\alpha_{f}}{\alpha_{fl}}$ [cite: 290]
* **Chemotactic Factors**:
  * [cite_start]1D Model: $\eta := \frac{L\chi}{\kappa_{l}\alpha_{fl}\rho_{typ}}$ [cite: 53]
  * [cite_start]2D Model: $\eta_{x} := \frac{L\chi_{x}}{\kappa_{l}\alpha_{fl}\rho_{typ}}$ [cite: 290]
  * [cite_start]2D Model: $\eta_{y} := \frac{L\chi_{y}}{\kappa_{l}\alpha_{fl}\rho_{typ}}$ [cite: 290]