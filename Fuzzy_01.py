# Rule-Base Dynamic Simulation of Valve tray in a Distillation Column 

# This script implements a dynamic simulator for a single valve tray
# using a cascade of 11 fuzzy inference systems (FIS).
# It models hydraulic,thermal and physical property dynamics over time.
# The simulation includes a step disturbance in reflux at t=50 and aggregates
# results for three tray slope categories (Upslope, Center, Downslope).

# Library Imports

import numpy as np          
import skfuzzy as fuzz      
from skfuzzy import control as ctrl  
import pandas as pd         
import matplotlib.pyplot as plt    
from collections import deque


# Universes of Discourse

uni_01 = np.linspace(0, 1, 50)               # Normalized index (0 to 1)
uni_h  = np.linspace(0, 0.20, 50)            # Liquid height on the tray (m)
uni_T  = np.linspace(273, 400, 50)           # Temperature (K)
uni_rho = np.linspace(0.5, 5.0, 50)          # Vapor density (kg/m³)
uni_flow = np.linspace(0, 0.02, 50)          # Liquid/Vapor flow rates (normalized)
uni_muL = np.linspace(0.0003, 0.02, 50)      # Liquid dynamic viscosity (Pa.s)
uni_muV = np.linspace(0.00001, 0.00005, 50)  # Vapor dynamic viscosity (Pa.s)
uni_MW = np.linspace(20, 200, 50)            # Molecular weight (kg/kmol)
uni_uV = np.linspace(-50, 50, 50)            # Vapor velocity through holes (m/s, signed)
uni_ReV = np.linspace(0, 50000, 50)          # Vapor Reynolds number (-)
uni_geom = np.linspace(0, 10, 50)            # Geometric angle (degrees)
uni_dh = np.linspace(0, 0.05, 50)            # Hole diameter (m)
uni_mv = np.linspace(0.01, 0.3, 50)          # Valve mass (kg)
uni_ks = np.linspace(100, 2000, 50)          # Spring stiffness (N/m)
uni_pitch = np.linspace(0.05, 0.25, 50)      # Hole pitch (m)
uni_shape = np.linspace(1, 3, 50)            # Hole shape factor (-)
uni_pattern = np.linspace(0, 1, 50)          # Hole pattern factor (-)
uni_Tsp = np.linspace(0.3, 0.9, 50)          # Tray spacing (m)
uni_Adc = np.linspace(0.05, 0.5, 50)         # Downcomer area (m²)
uni_hw = np.linspace(0.02, 0.15, 50)         # Weir height (m)
uni_pos = np.linspace(-1, 1, 50)             # Tray slope position (-1 to 1)
uni_loc = np.linspace(0, 1, 50)              # Tray location in column (0=top, 1=bottom)
uni_dp_tot = np.linspace(-50, 50, 50)        # Total pressure drop (signed)
uni_dp_tot_crisp = np.linspace(-50, 50, 50)  # Crisp total pressure drop (output)
uni_P = np.linspace(80, 120, 50)             # Pressure (kPa)


# Slope Aggregation Configuration

SLOPE_CATEGORIES = {'Upslope': -0.7,'Center': 0.0,'Downslope': 0.7}
WEIGHTS = {'Upslope': 0.30, 'Center': 0.40, 'Downslope': 0.30}


# Fuzzy Variable Definitions 

# CURRENT STATE (k)

h = ctrl.Antecedent(uni_h, 'h')
h['Very low']  = fuzz.gaussmf(h.universe, 0.000, 0.0212)
h['Low']       = fuzz.gaussmf(h.universe, 0.050, 0.0170)
h['Medium']    = fuzz.gaussmf(h.universe, 0.090, 0.0170)
h['High']      = fuzz.gaussmf(h.universe, 0.140, 0.0212)
h['Very high'] = fuzz.gaussmf(h.universe, 0.200, 0.0255)

T = ctrl.Antecedent(uni_T, 'T')
T['Very cold'] = fuzz.gaussmf(T.universe, 273, 15.7)
T['Cold']      = fuzz.gaussmf(T.universe, 310, 10.6)
T['Warm']      = fuzz.gaussmf(T.universe, 335, 10.6)
T['Hot']       = fuzz.gaussmf(T.universe, 365, 12.7)
T['Very hot']  = fuzz.gaussmf(T.universe, 400, 14.9)

rhoV = ctrl.Antecedent(uni_rho, 'rhoV')
rhoV['Very low'] = fuzz.gaussmf(rhoV.universe, 0.5, 0.552)
rhoV['Low']      = fuzz.gaussmf(rhoV.universe, 1.8, 0.425)
rhoV['Medium']   = fuzz.gaussmf(rhoV.universe, 2.8, 0.425)
rhoV['High']     = fuzz.gaussmf(rhoV.universe, 4.0, 0.425)
rhoV['Very high']= fuzz.gaussmf(rhoV.universe, 5.0, 0.425)

reflux = ctrl.Antecedent(uni_flow, 'reflux')
reflux['Very low'] = fuzz.gaussmf(reflux.universe, 0.000, 0.00297)
reflux['Low']      = fuzz.gaussmf(reflux.universe, 0.007, 0.00170)
reflux['Medium']   = fuzz.gaussmf(reflux.universe, 0.011, 0.00170)
reflux['High']     = fuzz.gaussmf(reflux.universe, 0.015, 0.00170)
reflux['Very high']= fuzz.gaussmf(reflux.universe, 0.020, 0.00212)

muL = ctrl.Antecedent(uni_muL, 'muL')
muL['Very low'] = fuzz.gaussmf(muL.universe, 0.0003, 0.00115)
muL['Low']      = fuzz.gaussmf(muL.universe, 0.003, 0.00170)
muL['Medium']   = fuzz.gaussmf(muL.universe, 0.007, 0.00170)
muL['High']     = fuzz.gaussmf(muL.universe, 0.013, 0.00255)
muL['Very high']= fuzz.gaussmf(muL.universe, 0.020, 0.00297)

muV = ctrl.Antecedent(uni_muV, 'muV')
muV['Very low'] = fuzz.gaussmf(muV.universe, 0.00001, 0.0000051)
muV['Low']      = fuzz.gaussmf(muV.universe, 0.000022, 0.00000255)
muV['Medium']   = fuzz.gaussmf(muV.universe, 0.000028, 0.00000255)
muV['High']     = fuzz.gaussmf(muV.universe, 0.000036, 0.0000034)
muV['Very high']= fuzz.gaussmf(muV.universe, 0.00005, 0.00000595)

sigma = ctrl.Antecedent(np.linspace(0.02, 0.07, 50), 'sigma')
sigma['Very low'] = fuzz.gaussmf(sigma.universe, 0.020, 0.00637)
sigma['Low']      = fuzz.gaussmf(sigma.universe, 0.035, 0.00425)
sigma['Medium']   = fuzz.gaussmf(sigma.universe, 0.045, 0.00425)
sigma['High']     = fuzz.gaussmf(sigma.universe, 0.055, 0.00425)
sigma['Very high']= fuzz.gaussmf(sigma.universe, 0.070, 0.00637)

L_in = ctrl.Antecedent(uni_flow, 'L_in')
L_in['Very low'] = fuzz.gaussmf(L_in.universe, 0.000, 0.00297)
L_in['Low']      = fuzz.gaussmf(L_in.universe, 0.007, 0.00170)
L_in['Medium']   = fuzz.gaussmf(L_in.universe, 0.011, 0.00170)
L_in['High']     = fuzz.gaussmf(L_in.universe, 0.015, 0.00170)
L_in['Very high']= fuzz.gaussmf(L_in.universe, 0.020, 0.00212)

MW = ctrl.Antecedent(uni_MW, 'MW')
MW['Very light'] = fuzz.gaussmf(MW.universe, 20, 25.5)
MW['Light']      = fuzz.gaussmf(MW.universe, 80, 17.0)
MW['Medium']     = fuzz.gaussmf(MW.universe, 120, 17.0)
MW['Heavy']      = fuzz.gaussmf(MW.universe, 160, 17.0)
MW['Very heavy'] = fuzz.gaussmf(MW.universe, 200, 17.0)

P_below = ctrl.Antecedent(uni_P, 'P_below')
P_below['Very low']   = fuzz.gaussmf(P_below.universe, 85, 5)
P_below['Low']        = fuzz.gaussmf(P_below.universe, 90, 5)
P_below['Medium']     = fuzz.gaussmf(P_below.universe, 95, 5)
P_below['High']       = fuzz.gaussmf(P_below.universe, 105, 5)
P_below['Very high']  = fuzz.gaussmf(P_below.universe, 115, 5)

P_above = ctrl.Antecedent(uni_P, 'P_above')
P_above['Very low']   = fuzz.gaussmf(P_above.universe, 85, 5)
P_above['Low']        = fuzz.gaussmf(P_above.universe, 90, 5)
P_above['Medium']     = fuzz.gaussmf(P_above.universe, 95, 5)
P_above['High']       = fuzz.gaussmf(P_above.universe, 105, 5)
P_above['Very high']  = fuzz.gaussmf(P_above.universe, 115, 5)


# Past State Variables (k-1)

h_prev = ctrl.Antecedent(uni_h, 'h_prev')
h_prev['Very low']  = fuzz.gaussmf(h_prev.universe, 0.000, 0.0212)
h_prev['Low']       = fuzz.gaussmf(h_prev.universe, 0.050, 0.0170)
h_prev['Medium']    = fuzz.gaussmf(h_prev.universe, 0.090, 0.0170)
h_prev['High']      = fuzz.gaussmf(h_prev.universe, 0.140, 0.0212)
h_prev['Very high'] = fuzz.gaussmf(h_prev.universe, 0.200, 0.0255)

T_prev = ctrl.Antecedent(uni_T, 'T_prev')
T_prev['Very cold'] = fuzz.gaussmf(T_prev.universe, 273, 15.7)
T_prev['Cold']      = fuzz.gaussmf(T_prev.universe, 310, 10.6)
T_prev['Warm']      = fuzz.gaussmf(T_prev.universe, 335, 10.6)
T_prev['Hot']       = fuzz.gaussmf(T_prev.universe, 365, 12.7)
T_prev['Very hot']  = fuzz.gaussmf(T_prev.universe, 400, 14.9)

rhoV_prev = ctrl.Antecedent(uni_rho, 'rhoV_prev')
rhoV_prev['Very low'] = fuzz.gaussmf(rhoV_prev.universe, 0.5, 0.552)
rhoV_prev['Low']      = fuzz.gaussmf(rhoV_prev.universe, 1.8, 0.425)
rhoV_prev['Medium']   = fuzz.gaussmf(rhoV_prev.universe, 2.8, 0.425)
rhoV_prev['High']     = fuzz.gaussmf(rhoV_prev.universe, 4.0, 0.425)
rhoV_prev['Very high']= fuzz.gaussmf(rhoV_prev.universe, 5.0, 0.425)

reflux_prev = ctrl.Antecedent(uni_flow, 'reflux_prev')
reflux_prev['Very low'] = fuzz.gaussmf(reflux_prev.universe, 0.000, 0.00297)
reflux_prev['Low']      = fuzz.gaussmf(reflux_prev.universe, 0.007, 0.00170)
reflux_prev['Medium']   = fuzz.gaussmf(reflux_prev.universe, 0.011, 0.00170)
reflux_prev['High']     = fuzz.gaussmf(reflux_prev.universe, 0.015, 0.00170)
reflux_prev['Very high']= fuzz.gaussmf(reflux_prev.universe, 0.020, 0.00212)

muL_prev = ctrl.Antecedent(uni_muL, 'muL_prev')
muL_prev['Very low'] = fuzz.gaussmf(muL_prev.universe, 0.0003, 0.00115)
muL_prev['Low']      = fuzz.gaussmf(muL_prev.universe, 0.003, 0.00170)
muL_prev['Medium']   = fuzz.gaussmf(muL_prev.universe, 0.007, 0.00170)
muL_prev['High']     = fuzz.gaussmf(muL_prev.universe, 0.013, 0.00255)
muL_prev['Very high']= fuzz.gaussmf(muL_prev.universe, 0.020, 0.00297)

muV_prev = ctrl.Antecedent(uni_muV, 'muV_prev')
muV_prev['Very low'] = fuzz.gaussmf(muV_prev.universe, 0.00001, 0.0000051)
muV_prev['Low']      = fuzz.gaussmf(muV_prev.universe, 0.000022, 0.00000255)
muV_prev['Medium']   = fuzz.gaussmf(muV_prev.universe, 0.000028, 0.00000255)
muV_prev['High']     = fuzz.gaussmf(muV_prev.universe, 0.000036, 0.0000034)
muV_prev['Very high']= fuzz.gaussmf(muV_prev.universe, 0.00005, 0.00000595)

sigma_prev = ctrl.Antecedent(np.linspace(0.02, 0.07, 50), 'sigma_prev')
sigma_prev['Very low'] = fuzz.gaussmf(sigma_prev.universe, 0.020, 0.00637)
sigma_prev['Low']      = fuzz.gaussmf(sigma_prev.universe, 0.035, 0.00425)
sigma_prev['Medium']   = fuzz.gaussmf(sigma_prev.universe, 0.045, 0.00425)
sigma_prev['High']     = fuzz.gaussmf(sigma_prev.universe, 0.055, 0.00425)
sigma_prev['Very high']= fuzz.gaussmf(sigma_prev.universe, 0.070, 0.00637)

L_in_prev = ctrl.Antecedent(uni_flow, 'L_in_prev')
L_in_prev['Very low'] = fuzz.gaussmf(L_in_prev.universe, 0.000, 0.00297)
L_in_prev['Low']      = fuzz.gaussmf(L_in_prev.universe, 0.007, 0.00170)
L_in_prev['Medium']   = fuzz.gaussmf(L_in_prev.universe, 0.011, 0.00170)
L_in_prev['High']     = fuzz.gaussmf(L_in_prev.universe, 0.015, 0.00170)
L_in_prev['Very high']= fuzz.gaussmf(L_in_prev.universe, 0.020, 0.00212)

P_below_prev = ctrl.Antecedent(uni_P, 'P_below_prev')
P_below_prev['Very low']   = fuzz.gaussmf(P_below_prev.universe, 85, 5)
P_below_prev['Low']        = fuzz.gaussmf(P_below_prev.universe, 90, 5)
P_below_prev['Medium']     = fuzz.gaussmf(P_below_prev.universe, 95, 5)
P_below_prev['High']       = fuzz.gaussmf(P_below_prev.universe, 105, 5)
P_below_prev['Very high']  = fuzz.gaussmf(P_below_prev.universe, 115, 5)

P_above_prev = ctrl.Antecedent(uni_P, 'P_above_prev')
P_above_prev['Very low']   = fuzz.gaussmf(P_above_prev.universe, 85, 5)
P_above_prev['Low']        = fuzz.gaussmf(P_above_prev.universe, 90, 5)
P_above_prev['Medium']     = fuzz.gaussmf(P_above_prev.universe, 95, 5)
P_above_prev['High']       = fuzz.gaussmf(P_above_prev.universe, 105, 5)
P_above_prev['Very high']  = fuzz.gaussmf(P_above_prev.universe, 115, 5)


# Future State Variables (k+1)

h_next = ctrl.Consequent(uni_h, 'h_next')
h_next['Very low']  = fuzz.gaussmf(h_next.universe, 0.000, 0.0212)
h_next['Low']       = fuzz.gaussmf(h_next.universe, 0.050, 0.0170)
h_next['Medium']    = fuzz.gaussmf(h_next.universe, 0.090, 0.0170)
h_next['High']      = fuzz.gaussmf(h_next.universe, 0.140, 0.0212)
h_next['Very high'] = fuzz.gaussmf(h_next.universe, 0.200, 0.0255)

T_next = ctrl.Consequent(uni_T, 'T_next')
T_next['Very cold'] = fuzz.gaussmf(T_next.universe, 273, 15.7)
T_next['Cold']      = fuzz.gaussmf(T_next.universe, 310, 10.6)
T_next['Warm']      = fuzz.gaussmf(T_next.universe, 335, 10.6)
T_next['Hot']       = fuzz.gaussmf(T_next.universe, 365, 12.7)
T_next['Very hot']  = fuzz.gaussmf(T_next.universe, 400, 14.9)

rhoV_next = ctrl.Consequent(uni_rho, 'rhoV_next')
rhoV_next['Very low'] = fuzz.gaussmf(rhoV_next.universe, 0.5, 0.552)
rhoV_next['Low']      = fuzz.gaussmf(rhoV_next.universe, 1.8, 0.425)
rhoV_next['Medium']   = fuzz.gaussmf(rhoV_next.universe, 2.8, 0.425)
rhoV_next['High']     = fuzz.gaussmf(rhoV_next.universe, 4.0, 0.425)
rhoV_next['Very high']= fuzz.gaussmf(rhoV_next.universe, 5.0, 0.425)

reflux_next = ctrl.Consequent(uni_flow, 'reflux_next')
reflux_next['Very low'] = fuzz.gaussmf(reflux_next.universe, 0.000, 0.00297)
reflux_next['Low']      = fuzz.gaussmf(reflux_next.universe, 0.007, 0.00170)
reflux_next['Medium']   = fuzz.gaussmf(reflux_next.universe, 0.011, 0.00170)
reflux_next['High']     = fuzz.gaussmf(reflux_next.universe, 0.015, 0.00170)
reflux_next['Very high']= fuzz.gaussmf(reflux_next.universe, 0.020, 0.00212)

muL_next = ctrl.Consequent(uni_muL, 'muL_next')
muL_next['Very low'] = fuzz.gaussmf(muL_next.universe, 0.0003, 0.00115)
muL_next['Low']      = fuzz.gaussmf(muL_next.universe, 0.003, 0.00170)
muL_next['Medium']   = fuzz.gaussmf(muL_next.universe, 0.007, 0.00170)
muL_next['High']     = fuzz.gaussmf(muL_next.universe, 0.013, 0.00255)
muL_next['Very high']= fuzz.gaussmf(muL_next.universe, 0.020, 0.00297)

muV_next = ctrl.Consequent(uni_muV, 'muV_next')
muV_next['Very low'] = fuzz.gaussmf(muV_next.universe, 0.00001, 0.0000051)
muV_next['Low']      = fuzz.gaussmf(muV_next.universe, 0.000022, 0.00000255)
muV_next['Medium']   = fuzz.gaussmf(muV_next.universe, 0.000028, 0.00000255)
muV_next['High']     = fuzz.gaussmf(muV_next.universe, 0.000036, 0.0000034)
muV_next['Very high']= fuzz.gaussmf(muV_next.universe, 0.00005, 0.00000595)

sigma_next = ctrl.Consequent(np.linspace(0.02, 0.07, 50), 'sigma_next')
sigma_next['Very low'] = fuzz.gaussmf(sigma_next.universe, 0.020, 0.00637)
sigma_next['Low']      = fuzz.gaussmf(sigma_next.universe, 0.035, 0.00425)
sigma_next['Medium']   = fuzz.gaussmf(sigma_next.universe, 0.045, 0.00425)
sigma_next['High']     = fuzz.gaussmf(sigma_next.universe, 0.055, 0.00425)
sigma_next['Very high']= fuzz.gaussmf(sigma_next.universe, 0.070, 0.00637)

L_in_next = ctrl.Consequent(uni_flow, 'L_in_next')
L_in_next['Very low'] = fuzz.gaussmf(L_in_next.universe, 0.000, 0.00297)
L_in_next['Low']      = fuzz.gaussmf(L_in_next.universe, 0.007, 0.00170)
L_in_next['Medium']   = fuzz.gaussmf(L_in_next.universe, 0.011, 0.00170)
L_in_next['High']     = fuzz.gaussmf(L_in_next.universe, 0.015, 0.00170)
L_in_next['Very high']= fuzz.gaussmf(L_in_next.universe, 0.020, 0.00212)

P_below_next = ctrl.Consequent(uni_P, 'P_below_next')
P_below_next['Very low']   = fuzz.gaussmf(P_below_next.universe, 85, 5)
P_below_next['Low']        = fuzz.gaussmf(P_below_next.universe, 90, 5)
P_below_next['Medium']     = fuzz.gaussmf(P_below_next.universe, 95, 5)
P_below_next['High']       = fuzz.gaussmf(P_below_next.universe, 105, 5)
P_below_next['Very high']  = fuzz.gaussmf(P_below_next.universe, 115, 5)

P_above_next = ctrl.Consequent(uni_P, 'P_above_next')
P_above_next['Very low']   = fuzz.gaussmf(P_above_next.universe, 85, 5)
P_above_next['Low']        = fuzz.gaussmf(P_above_next.universe, 90, 5)
P_above_next['Medium']     = fuzz.gaussmf(P_above_next.universe, 95, 5)
P_above_next['High']       = fuzz.gaussmf(P_above_next.universe, 105, 5)
P_above_next['Very high']  = fuzz.gaussmf(P_above_next.universe, 115, 5)

# Total Pressure Drop (Magnitude Set)
dp_tot = ctrl.Antecedent(uni_dp_tot, 'dp_tot')
dp_tot['Very low']  = fuzz.gaussmf(dp_tot.universe, 5, 5)
dp_tot['Low']       = fuzz.gaussmf(dp_tot.universe, 15, 7)
dp_tot['Medium']    = fuzz.gaussmf(dp_tot.universe, 25, 7)
dp_tot['High']      = fuzz.gaussmf(dp_tot.universe, 35, 7)
dp_tot['Very high'] = fuzz.gaussmf(dp_tot.universe, 45, 5)
# Total Pressure Drop (Signed Set)
dp_tot['Negative large'] = fuzz.gaussmf(dp_tot.universe, -35, 8)
dp_tot['Negative small'] = fuzz.gaussmf(dp_tot.universe, -15, 8)
dp_tot['Zero']           = fuzz.gaussmf(dp_tot.universe,   0, 8)
dp_tot['Positive small'] = fuzz.gaussmf(dp_tot.universe,  15, 8)
dp_tot['Positive large'] = fuzz.gaussmf(dp_tot.universe,  35, 8)

# Constant Geometry or Design Parameters

pos = ctrl.Antecedent(uni_pos, 'pos')
pos['Upslope']   = fuzz.gaussmf(pos.universe, -1.0, 0.425)
pos['Center']    = fuzz.gaussmf(pos.universe, 0.0, 0.425)
pos['Downslope'] = fuzz.gaussmf(pos.universe, 1.0, 0.425)

theta = ctrl.Antecedent(uni_geom, 'theta')
theta['Flat']      = fuzz.gaussmf(theta.universe, 0.0, 2.12)
theta['Moderate']  = fuzz.gaussmf(theta.universe, 5.0, 2.12)
theta['Steep']     = fuzz.gaussmf(theta.universe, 10.0, 2.12)

d_h = ctrl.Antecedent(uni_dh, 'd_h')
d_h['Small']  = fuzz.gaussmf(d_h.universe, 0.000, 0.0106)
d_h['Medium'] = fuzz.gaussmf(d_h.universe, 0.025, 0.0106)
d_h['Large']  = fuzz.gaussmf(d_h.universe, 0.050, 0.0106)

m_v = ctrl.Antecedent(uni_mv, 'm_v')
m_v['Light']  = fuzz.gaussmf(m_v.universe, 0.010, 0.0637)
m_v['Medium'] = fuzz.gaussmf(m_v.universe, 0.160, 0.0595)
m_v['Heavy']  = fuzz.gaussmf(m_v.universe, 0.300, 0.0595)

k_s = ctrl.Antecedent(uni_ks, 'k_s')
k_s['Soft']   = fuzz.gaussmf(k_s.universe, 100, 467)
k_s['Medium'] = fuzz.gaussmf(k_s.universe, 1200, 340)
k_s['Stiff']  = fuzz.gaussmf(k_s.universe, 2000, 340)

pitch = ctrl.Antecedent(uni_pitch, 'pitch')
pitch['Narrow'] = fuzz.gaussmf(pitch.universe, 0.050, 0.051)
pitch['Medium'] = fuzz.gaussmf(pitch.universe, 0.170, 0.034)
pitch['Wide']   = fuzz.gaussmf(pitch.universe, 0.250, 0.034)

T_spacing = ctrl.Antecedent(uni_Tsp, 'T_spacing')
T_spacing['Small']  = fuzz.gaussmf(T_spacing.universe, 0.30, 0.17)
T_spacing['Medium'] = fuzz.gaussmf(T_spacing.universe, 0.70, 0.085)
T_spacing['Large']  = fuzz.gaussmf(T_spacing.universe, 0.90, 0.085)

A_dc = ctrl.Antecedent(uni_Adc, 'A_dc')
A_dc['Small']  = fuzz.gaussmf(A_dc.universe, 0.050, 0.106)
A_dc['Medium'] = fuzz.gaussmf(A_dc.universe, 0.300, 0.085)
A_dc['Large']  = fuzz.gaussmf(A_dc.universe, 0.500, 0.085)

h_w = ctrl.Antecedent(uni_hw, 'h_w')
h_w['Low']    = fuzz.gaussmf(h_w.universe, 0.020, 0.034)
h_w['Medium'] = fuzz.gaussmf(h_w.universe, 0.100, 0.0212)
h_w['High']   = fuzz.gaussmf(h_w.universe, 0.150, 0.0212)

tray_location = ctrl.Antecedent(uni_loc, 'tray_location')
tray_location['Top']    = fuzz.gaussmf(tray_location.universe, 0.0, 0.212)
tray_location['Middle'] = fuzz.gaussmf(tray_location.universe, 0.5, 0.212)
tray_location['Bottom'] = fuzz.gaussmf(tray_location.universe, 1.0, 0.212)

shape = ctrl.Antecedent(uni_shape, 'shape')
shape['Round']       = fuzz.gaussmf(shape.universe, 1.0, 0.425)
shape['Rectangular'] = fuzz.gaussmf(shape.universe, 2.0, 0.425)
shape['Push']        = fuzz.gaussmf(shape.universe, 3.0, 0.425)

pattern = ctrl.Antecedent(uni_pattern, 'pattern')
pattern['Square']     = fuzz.gaussmf(pattern.universe, 0.0, 0.425)
pattern['Triangular'] = fuzz.gaussmf(pattern.universe, 1.0, 0.425)


# Cross-Coupling Levels (Feedback Indices)
 
flood_level = ctrl.Antecedent(uni_01, 'flood_level')
flood_level['None']      = fuzz.gaussmf(flood_level.universe, 0.00, 0.085)
flood_level['Incipient'] = fuzz.gaussmf(flood_level.universe, 0.20, 0.085)
flood_level['Light']     = fuzz.gaussmf(flood_level.universe, 0.45, 0.106)
flood_level['Moderate']  = fuzz.gaussmf(flood_level.universe, 0.72, 0.115)
flood_level['Full']      = fuzz.gaussmf(flood_level.universe, 1.00, 0.119)

weep_level = ctrl.Antecedent(uni_01, 'weep_level')
weep_level['None']     = fuzz.gaussmf(weep_level.universe, 0.00, 0.085)
weep_level['Low']      = fuzz.gaussmf(weep_level.universe, 0.20, 0.085)
weep_level['Moderate'] = fuzz.gaussmf(weep_level.universe, 0.45, 0.106)
weep_level['High']     = fuzz.gaussmf(weep_level.universe, 0.72, 0.115)
weep_level['Severe']   = fuzz.gaussmf(weep_level.universe, 1.00, 0.119)

entr_level = ctrl.Antecedent(uni_01, 'entr_level')
entr_level['None']     = fuzz.gaussmf(entr_level.universe, 0.00, 0.085)
entr_level['Low']      = fuzz.gaussmf(entr_level.universe, 0.20, 0.085)
entr_level['Moderate'] = fuzz.gaussmf(entr_level.universe, 0.45, 0.106)
entr_level['High']     = fuzz.gaussmf(entr_level.universe, 0.72, 0.115)
entr_level['Severe']   = fuzz.gaussmf(entr_level.universe, 1.00, 0.119)

aer_in = ctrl.Antecedent(uni_01, 'aer_in')
aer_in['Very low']  = fuzz.gaussmf(aer_in.universe, 0.00, 0.085)
aer_in['Low']       = fuzz.gaussmf(aer_in.universe, 0.20, 0.085)
aer_in['Medium']    = fuzz.gaussmf(aer_in.universe, 0.40, 0.085)
aer_in['High']      = fuzz.gaussmf(aer_in.universe, 0.62, 0.093)
aer_in['Very high'] = fuzz.gaussmf(aer_in.universe, 1.00, 0.161)

dcb_in = ctrl.Antecedent(uni_01, 'dcb_in')
dcb_in['Very low']  = fuzz.gaussmf(dcb_in.universe, 0.00, 0.085)
dcb_in['Low']       = fuzz.gaussmf(dcb_in.universe, 0.20, 0.085)
dcb_in['Medium']    = fuzz.gaussmf(dcb_in.universe, 0.45, 0.106)
dcb_in['High']      = fuzz.gaussmf(dcb_in.universe, 0.72, 0.115)
dcb_in['Critical']  = fuzz.gaussmf(dcb_in.universe, 1.00, 0.119)


# Algebric Outputs 

flood = ctrl.Consequent(uni_01, 'flood')
flood['None']      = fuzz.gaussmf(flood.universe, 0.00, 0.085)
flood['Incipient'] = fuzz.gaussmf(flood.universe, 0.20, 0.085)
flood['Light']     = fuzz.gaussmf(flood.universe, 0.45, 0.106)
flood['Moderate']  = fuzz.gaussmf(flood.universe, 0.72, 0.115)
flood['Full']      = fuzz.gaussmf(flood.universe, 1.00, 0.119)

weep = ctrl.Consequent(uni_01, 'weep')
weep['None']     = fuzz.gaussmf(weep.universe, 0.00, 0.085)
weep['Low']      = fuzz.gaussmf(weep.universe, 0.20, 0.085)
weep['Moderate'] = fuzz.gaussmf(weep.universe, 0.45, 0.106)
weep['High']     = fuzz.gaussmf(weep.universe, 0.72, 0.115)
weep['Severe']   = fuzz.gaussmf(weep.universe, 1.00, 0.119)

entr = ctrl.Consequent(uni_01, 'entr')
entr['None']     = fuzz.gaussmf(entr.universe, 0.00, 0.085)
entr['Low']      = fuzz.gaussmf(entr.universe, 0.20, 0.085)
entr['Moderate'] = fuzz.gaussmf(entr.universe, 0.45, 0.106)
entr['High']     = fuzz.gaussmf(entr.universe, 0.72, 0.115)
entr['Severe']   = fuzz.gaussmf(entr.universe, 1.00, 0.119)


aer = ctrl.Consequent(uni_01, 'aer')
aer['Very low']  = fuzz.gaussmf(aer.universe, 0.00, 0.085)
aer['Low']       = fuzz.gaussmf(aer.universe, 0.20, 0.085)
aer['Medium']    = fuzz.gaussmf(aer.universe, 0.45, 0.106)
aer['High']      = fuzz.gaussmf(aer.universe, 0.72, 0.115)
aer['Very high'] = fuzz.gaussmf(aer.universe, 1.00, 0.119)

dcb = ctrl.Consequent(uni_01, 'dcb')
dcb['Very low']  = fuzz.gaussmf(dcb.universe, 0.00, 0.085)
dcb['Low']       = fuzz.gaussmf(dcb.universe, 0.20, 0.085)
dcb['Medium']    = fuzz.gaussmf(dcb.universe, 0.45, 0.106)
dcb['High']      = fuzz.gaussmf(dcb.universe, 0.72, 0.115)
dcb['Critical']  = fuzz.gaussmf(dcb.universe, 1.00, 0.119)

eff = ctrl.Consequent(uni_01, 'eff')
eff['Very poor'] = fuzz.gaussmf(eff.universe, 0.00, 0.085)
eff['Poor']      = fuzz.gaussmf(eff.universe, 0.20, 0.085)
eff['Fair']      = fuzz.gaussmf(eff.universe, 0.45, 0.106)
eff['Good']      = fuzz.gaussmf(eff.universe, 0.72, 0.115)
eff['Excellent'] = fuzz.gaussmf(eff.universe, 1.00, 0.119)

stab = ctrl.Consequent(uni_01, 'stab')
stab['Stable']             = fuzz.gaussmf(stab.universe, 0.00, 0.085)
stab['Mildly oscillatory'] = fuzz.gaussmf(stab.universe, 0.20, 0.085)
stab['Oscillatory']        = fuzz.gaussmf(stab.universe, 0.45, 0.106)
stab['Highly oscillatory'] = fuzz.gaussmf(stab.universe, 0.72, 0.115)
stab['Chaotic']            = fuzz.gaussmf(stab.universe, 1.00, 0.119)

foam = ctrl.Consequent(uni_01, 'foam')
foam['None']     = fuzz.gaussmf(foam.universe, 0.00, 0.085)
foam['Low']      = fuzz.gaussmf(foam.universe, 0.20, 0.085)
foam['Moderate'] = fuzz.gaussmf(foam.universe, 0.45, 0.106)
foam['High']     = fuzz.gaussmf(foam.universe, 0.72, 0.115)
foam['Severe']   = fuzz.gaussmf(foam.universe, 1.00, 0.119)

ripple = ctrl.Consequent(uni_01, 'ripple')
ripple['None']     = fuzz.gaussmf(ripple.universe, 0.00, 0.085)
ripple['Low']      = fuzz.gaussmf(ripple.universe, 0.20, 0.085)
ripple['Moderate'] = fuzz.gaussmf(ripple.universe, 0.45, 0.106)
ripple['High']     = fuzz.gaussmf(ripple.universe, 0.72, 0.115)
ripple['Severe']   = fuzz.gaussmf(ripple.universe, 1.00, 0.119)

uV = ctrl.Consequent(uni_uV, 'uV')
uV['Negative large']  = fuzz.gaussmf(uV.universe, -35, 10)
uV['Negative small']  = fuzz.gaussmf(uV.universe, -15, 10)
uV['Zero']            = fuzz.gaussmf(uV.universe,    0,  8)
uV['Positive small']  = fuzz.gaussmf(uV.universe,   15, 10)
uV['Positive large']  = fuzz.gaussmf(uV.universe,   35, 10)

ReV = ctrl.Consequent(uni_ReV, 'ReV')
ReV['Laminar']        = fuzz.gaussmf(ReV.universe, 0, 6370)
ReV['Low transition'] = fuzz.gaussmf(ReV.universe, 15000, 4247)
ReV['Transition']     = fuzz.gaussmf(ReV.universe, 25000, 4247)
ReV['High transition']= fuzz.gaussmf(ReV.universe, 35000, 4247)
ReV['Turbulent']      = fuzz.gaussmf(ReV.universe, 50000, 6370)

L_out = ctrl.Consequent(uni_flow, 'L_out')
L_out['Very low']  = fuzz.gaussmf(L_out.universe, 0.000, 0.00297)
L_out['Low']       = fuzz.gaussmf(L_out.universe, 0.007, 0.00170)
L_out['Medium']    = fuzz.gaussmf(L_out.universe, 0.011, 0.00170)
L_out['High']      = fuzz.gaussmf(L_out.universe, 0.015, 0.00170)
L_out['Very high'] = fuzz.gaussmf(L_out.universe, 0.020, 0.00212)

uV_in = ctrl.Antecedent(uni_uV, 'uV_in')
uV_in['Negative large']  = fuzz.gaussmf(uV.universe, -35, 10)
uV_in['Negative small']  = fuzz.gaussmf(uV.universe, -15, 10)
uV_in['Zero']            = fuzz.gaussmf(uV.universe,    0,  8)
uV_in['Positive small']  = fuzz.gaussmf(uV.universe,   15, 10)
uV_in['Positive large']  = fuzz.gaussmf(uV.universe,   35, 10)

dp_tot_crisp = ctrl.Consequent(uni_dp_tot_crisp, 'dp_tot_crisp')
dp_tot_crisp['Negative large'] = fuzz.gaussmf(dp_tot_crisp.universe, -35, 8)
dp_tot_crisp['Negative small'] = fuzz.gaussmf(dp_tot_crisp.universe, -15, 8)
dp_tot_crisp['Zero']           = fuzz.gaussmf(dp_tot_crisp.universe,   0, 8)
dp_tot_crisp['Positive small'] = fuzz.gaussmf(dp_tot_crisp.universe,  15, 8)
dp_tot_crisp['Positive large'] = fuzz.gaussmf(dp_tot_crisp.universe,  35, 8)



# Fuzzy Rules 

# Subsystem 1: Total Pressure Drop (dp_tot)
rules_dp_tot = []

# P_below = Very low
rules_dp_tot.append(ctrl.Rule(P_below['Very low'] & P_above['Very low'], dp_tot_crisp['Zero']))
rules_dp_tot.append(ctrl.Rule(P_below['Very low'] & P_above['Low'],      dp_tot_crisp['Negative small']))
rules_dp_tot.append(ctrl.Rule(P_below['Very low'] & P_above['Medium'],   dp_tot_crisp['Negative small']))
rules_dp_tot.append(ctrl.Rule(P_below['Very low'] & P_above['High'],     dp_tot_crisp['Negative large']))
rules_dp_tot.append(ctrl.Rule(P_below['Very low'] & P_above['Very high'],dp_tot_crisp['Negative large']))

# P_below = Low
rules_dp_tot.append(ctrl.Rule(P_below['Low'] & P_above['Very low'], dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['Low'] & P_above['Low'],      dp_tot_crisp['Zero']))
rules_dp_tot.append(ctrl.Rule(P_below['Low'] & P_above['Medium'],   dp_tot_crisp['Negative small']))
rules_dp_tot.append(ctrl.Rule(P_below['Low'] & P_above['High'],     dp_tot_crisp['Negative small']))
rules_dp_tot.append(ctrl.Rule(P_below['Low'] & P_above['Very high'],dp_tot_crisp['Negative large']))

# P_below = Medium
rules_dp_tot.append(ctrl.Rule(P_below['Medium'] & P_above['Very low'], dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['Medium'] & P_above['Low'],      dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['Medium'] & P_above['Medium'],   dp_tot_crisp['Zero']))
rules_dp_tot.append(ctrl.Rule(P_below['Medium'] & P_above['High'],     dp_tot_crisp['Negative small']))
rules_dp_tot.append(ctrl.Rule(P_below['Medium'] & P_above['Very high'],dp_tot_crisp['Negative small']))

# P_below = High
rules_dp_tot.append(ctrl.Rule(P_below['High'] & P_above['Very low'], dp_tot_crisp['Positive large']))
rules_dp_tot.append(ctrl.Rule(P_below['High'] & P_above['Low'],      dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['High'] & P_above['Medium'],   dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['High'] & P_above['High'],     dp_tot_crisp['Zero']))
rules_dp_tot.append(ctrl.Rule(P_below['High'] & P_above['Very high'],dp_tot_crisp['Negative small']))

# P_below = Very high
rules_dp_tot.append(ctrl.Rule(P_below['Very high'] & P_above['Very low'], dp_tot_crisp['Positive large']))
rules_dp_tot.append(ctrl.Rule(P_below['Very high'] & P_above['Low'],      dp_tot_crisp['Positive large']))
rules_dp_tot.append(ctrl.Rule(P_below['Very high'] & P_above['Medium'],   dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['Very high'] & P_above['High'],     dp_tot_crisp['Positive small']))
rules_dp_tot.append(ctrl.Rule(P_below['Very high'] & P_above['Very high'],dp_tot_crisp['Zero']))




# Subsystem 2: uV & ReV
# Calculates vapor velocity (uV) and Reynolds number (ReV) 
# based on pressure drop,vapor density, viscosity, and spring stiffness.

rules_aero = []

# uV: k_s = Soft, dp_tot = Negative large
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Very low'] & k_s['Soft'], uV['Negative large']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Low'] & k_s['Soft'],      uV['Negative large']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Medium'] & k_s['Soft'],   uV['Negative large']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['High'] & k_s['Soft'],     uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Very high'] & k_s['Soft'],uV['Negative small']))

# uV: k_s = Soft, dp_tot = Negative small
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Very low'] & k_s['Soft'], uV['Negative large']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Low'] & k_s['Soft'],      uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Medium'] & k_s['Soft'],   uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['High'] & k_s['Soft'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Very high'] & k_s['Soft'],uV['Zero']))

# uV: k_s = Soft, dp_tot = Zero
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Very low'] & k_s['Soft'], uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Low'] & k_s['Soft'],      uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Medium'] & k_s['Soft'],   uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['High'] & k_s['Soft'],     uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Very high'] & k_s['Soft'],uV['Negative small']))

# uV: k_s = Soft, dp_tot = Positive small
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Very low'] & k_s['Soft'], uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Low'] & k_s['Soft'],      uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Medium'] & k_s['Soft'],   uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['High'] & k_s['Soft'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Very high'] & k_s['Soft'],uV['Zero']))

# uV: k_s = Soft, dp_tot = Positive large
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Very low'] & k_s['Soft'], uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Low'] & k_s['Soft'],      uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Medium'] & k_s['Soft'],   uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['High'] & k_s['Soft'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Very high'] & k_s['Soft'],uV['Zero']))

# uV: k_s = Medium, dp_tot = Negative large
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Very low'] & k_s['Medium'], uV['Negative large']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Low'] & k_s['Medium'],      uV['Negative large']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Medium'] & k_s['Medium'],   uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['High'] & k_s['Medium'],     uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Very high'] & k_s['Medium'],uV['Zero']))

# uV: k_s = Medium, dp_tot = Negative small
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Very low'] & k_s['Medium'], uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Low'] & k_s['Medium'],      uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Medium'] & k_s['Medium'],   uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['High'] & k_s['Medium'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Very high'] & k_s['Medium'],uV['Zero']))

# uV: k_s = Medium, dp_tot = Zero
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Very low'] & k_s['Medium'], uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Low'] & k_s['Medium'],      uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Medium'] & k_s['Medium'],   uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['High'] & k_s['Medium'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Very high'] & k_s['Medium'],uV['Zero']))

# uV: k_s = Medium, dp_tot = Positive small
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Very low'] & k_s['Medium'], uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Low'] & k_s['Medium'],      uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Medium'] & k_s['Medium'],   uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['High'] & k_s['Medium'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Very high'] & k_s['Medium'],uV['Zero']))

# uV: k_s = Medium, dp_tot = Positive large
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Very low'] & k_s['Medium'], uV['Positive large']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Low'] & k_s['Medium'],      uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Medium'] & k_s['Medium'],   uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['High'] & k_s['Medium'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Very high'] & k_s['Medium'],uV['Zero']))

# uV: k_s = Stiff, dp_tot = Negative large
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Very low'] & k_s['Stiff'], uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Low'] & k_s['Stiff'],      uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Medium'] & k_s['Stiff'],   uV['Negative small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['High'] & k_s['Stiff'],     uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & rhoV['Very high'] & k_s['Stiff'],uV['Zero']))

# uV: k_s = Stiff, dp_tot = Negative small
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Very low'] & k_s['Stiff'], uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Low'] & k_s['Stiff'],      uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Medium'] & k_s['Stiff'],   uV['Zero']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['High'] & k_s['Stiff'],     uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & rhoV['Very high'] & k_s['Stiff'],uV['Positive small']))

# uV: k_s = Stiff, dp_tot = Zero
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Very low'] & k_s['Stiff'], uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Low'] & k_s['Stiff'],      uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Medium'] & k_s['Stiff'],   uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['High'] & k_s['Stiff'],     uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & rhoV['Very high'] & k_s['Stiff'],uV['Positive small']))

# uV: k_s = Stiff, dp_tot = Positive small
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Very low'] & k_s['Stiff'], uV['Positive large']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Low'] & k_s['Stiff'],      uV['Positive large']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Medium'] & k_s['Stiff'],   uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['High'] & k_s['Stiff'],     uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & rhoV['Very high'] & k_s['Stiff'],uV['Positive small']))

# uV: k_s = Stiff, dp_tot = Positive large
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Very low'] & k_s['Stiff'], uV['Positive large']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Low'] & k_s['Stiff'],      uV['Positive large']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Medium'] & k_s['Stiff'],   uV['Positive large']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['High'] & k_s['Stiff'],     uV['Positive small']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & rhoV['Very high'] & k_s['Stiff'],uV['Positive small']))


# ReV: dp_tot = Negative large
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & muV['Very low'], ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & muV['Low'],      ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & muV['Medium'],   ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & muV['High'],     ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative large'] & muV['Very high'],ReV['Laminar']))

# ReV: dp_tot = Negative small
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & muV['Very low'], ReV['Low transition']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & muV['Low'],      ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & muV['Medium'],   ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & muV['High'],     ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Negative small'] & muV['Very high'],ReV['Laminar']))

# ReV: dp_tot = Zero
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & muV['Very low'], ReV['Transition']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & muV['Low'],      ReV['Low transition']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & muV['Medium'],   ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & muV['High'],     ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Zero'] & muV['Very high'],ReV['Laminar']))

# ReV: dp_tot = Positive small
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & muV['Very low'], ReV['High transition']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & muV['Low'],      ReV['Transition']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & muV['Medium'],   ReV['Low transition']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & muV['High'],     ReV['Laminar']))
rules_aero.append(ctrl.Rule(dp_tot['Positive small'] & muV['Very high'],ReV['Laminar']))

# ReV: dp_tot = Positive large
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & muV['Very low'], ReV['Turbulent']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & muV['Low'],      ReV['High transition']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & muV['Medium'],   ReV['Transition']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & muV['High'],     ReV['Low transition']))
rules_aero.append(ctrl.Rule(dp_tot['Positive large'] & muV['Very high'],ReV['Laminar']))




# Subsystem 3: Weeping and Entrainment
# Weeping: liquid leaking down through holes (h vs dp_tot).
# Entrainment: liquid droplets carried up by vapor (uV, rhoV, T_spacing).

rules_weep_entr = []

# weep: h = Very low
rules_weep_entr.append(ctrl.Rule(h['Very low'] & dp_tot['Negative large'], weep['Low']))
rules_weep_entr.append(ctrl.Rule(h['Very low'] & dp_tot['Negative small'], weep['Low']))
rules_weep_entr.append(ctrl.Rule(h['Very low'] & dp_tot['Zero'],           weep['Low']))
rules_weep_entr.append(ctrl.Rule(h['Very low'] & dp_tot['Positive small'], weep['None']))
rules_weep_entr.append(ctrl.Rule(h['Very low'] & dp_tot['Positive large'], weep['None']))

# weep: h = Low
rules_weep_entr.append(ctrl.Rule(h['Low'] & dp_tot['Negative large'], weep['Moderate']))
rules_weep_entr.append(ctrl.Rule(h['Low'] & dp_tot['Negative small'], weep['Moderate']))
rules_weep_entr.append(ctrl.Rule(h['Low'] & dp_tot['Zero'],           weep['Low']))
rules_weep_entr.append(ctrl.Rule(h['Low'] & dp_tot['Positive small'], weep['None']))
rules_weep_entr.append(ctrl.Rule(h['Low'] & dp_tot['Positive large'], weep['None']))

# weep: h = Medium
rules_weep_entr.append(ctrl.Rule(h['Medium'] & dp_tot['Negative large'], weep['High']))
rules_weep_entr.append(ctrl.Rule(h['Medium'] & dp_tot['Negative small'], weep['Moderate']))
rules_weep_entr.append(ctrl.Rule(h['Medium'] & dp_tot['Zero'],           weep['Moderate']))
rules_weep_entr.append(ctrl.Rule(h['Medium'] & dp_tot['Positive small'], weep['Low']))
rules_weep_entr.append(ctrl.Rule(h['Medium'] & dp_tot['Positive large'], weep['Low']))

# weep: h = High
rules_weep_entr.append(ctrl.Rule(h['High'] & dp_tot['Negative large'], weep['Severe']))
rules_weep_entr.append(ctrl.Rule(h['High'] & dp_tot['Negative small'], weep['High']))
rules_weep_entr.append(ctrl.Rule(h['High'] & dp_tot['Zero'],           weep['Moderate']))
rules_weep_entr.append(ctrl.Rule(h['High'] & dp_tot['Positive small'], weep['Moderate']))
rules_weep_entr.append(ctrl.Rule(h['High'] & dp_tot['Positive large'], weep['Low']))

# weep: h = Very high
rules_weep_entr.append(ctrl.Rule(h['Very high'] & dp_tot['Negative large'], weep['Severe']))
rules_weep_entr.append(ctrl.Rule(h['Very high'] & dp_tot['Negative small'], weep['Severe']))
rules_weep_entr.append(ctrl.Rule(h['Very high'] & dp_tot['Zero'],           weep['High']))
rules_weep_entr.append(ctrl.Rule(h['Very high'] & dp_tot['Positive small'], weep['High']))
rules_weep_entr.append(ctrl.Rule(h['Very high'] & dp_tot['Positive large'], weep['Moderate']))


# entr: uV_in = Negative large, T_Spacing = Small
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Very low'] & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Low']      & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Medium']   & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['High']     & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Very high']& T_spacing['Small'], entr['None']))

# entr: uV_in = Negative large, T_Spacing = Medium
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Very low'] & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Low']      & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Medium']   & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['High']     & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Very high']& T_spacing['Medium'], entr['None']))

# entr: uV_in = Negative large, T_Spacing = Large
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Very low'] & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Low']      & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Medium']   & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['High']     & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative large'] & rhoV['Very high']& T_spacing['Large'], entr['None']))

# entr: uV_in = Negative small, T_Spacing = Small
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Very low'] & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Low']      & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Medium']   & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['High']     & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Very high']& T_spacing['Small'], entr['None']))

# entr: uV_in = Negative small, T_Spacing = Medium
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Very low'] & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Low']      & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Medium']   & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['High']     & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Very high']& T_spacing['Medium'], entr['None']))

# entr: uV_in = Negative small, T_Spacing = Large
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Very low'] & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Low']      & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Medium']   & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['High']     & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Negative small'] & rhoV['Very high']& T_spacing['Large'], entr['None']))

# entr: uV_in = Zero, T_Spacing = Small
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Very low'] & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Low']      & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Medium']   & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['High']     & T_spacing['Small'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Very high']& T_spacing['Small'], entr['None']))

# entr: uV_in = Zero, T_Spacing = Medium
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Very low'] & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Low']      & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Medium']   & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['High']     & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Very high']& T_spacing['Medium'], entr['None']))

# entr: uV_in = Zero, T_Spacing = Large
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Very low'] & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Low']      & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Medium']   & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['High']     & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Zero'] & rhoV['Very high']& T_spacing['Large'], entr['None']))

# entr: uV_in = Positive small, T_Spacing = Small
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Very low'] & T_spacing['Small'], entr['Low']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Low']      & T_spacing['Small'], entr['Moderate']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Medium']   & T_spacing['Small'], entr['Moderate']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['High']     & T_spacing['Small'], entr['Moderate']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Very high']& T_spacing['Small'], entr['High']))

# entr: uV_in = Positive small, T_Spacing = Medium
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Very low'] & T_spacing['Medium'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Low']      & T_spacing['Medium'], entr['Low']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Medium']   & T_spacing['Medium'], entr['Low']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['High']     & T_spacing['Medium'], entr['Low']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Very high']& T_spacing['Medium'], entr['Moderate']))

# entr: uV_in = Positive small, T_Spacing = Large
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Very low'] & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Low']      & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Medium']   & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['High']     & T_spacing['Large'], entr['None']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive small'] & rhoV['Very high']& T_spacing['Large'], entr['Low']))

# entr: uV_in = Positive large, T_Spacing = Small
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Very low'] & T_spacing['Small'], entr['High']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Low']      & T_spacing['Small'], entr['Severe']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Medium']   & T_spacing['Small'], entr['Severe']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['High']     & T_spacing['Small'], entr['Severe']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Very high']& T_spacing['Small'], entr['Severe']))

# entr: uV_in = Positive large, T_Spacing = Medium
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Very low'] & T_spacing['Medium'], entr['Moderate']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Low']      & T_spacing['Medium'], entr['High']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Medium']   & T_spacing['Medium'], entr['High']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['High']     & T_spacing['Medium'], entr['Severe']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Very high']& T_spacing['Medium'], entr['Severe']))

# entr: uV_in = Positive large, T_Spacing = Large
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Very low'] & T_spacing['Large'], entr['Low']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Low']      & T_spacing['Large'], entr['Moderate']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Medium']   & T_spacing['Large'], entr['Moderate']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['High']     & T_spacing['Large'], entr['High']))
rules_weep_entr.append(ctrl.Rule(uV_in['Positive large'] & rhoV['Very high']& T_spacing['Large'], entr['High']))




# Subsystem 4: Downcomer Backup (dcb)
# dcb indicates liquid backup in the downcomer (h, A_dc, dp_tot).

rules_dcb = []

# dcb: h = Very low, A_dc = Small
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Small'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Small'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Small'] & dp_tot['Zero'],            dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Small'] & dp_tot['Positive small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Small'] & dp_tot['Positive large'],  dcb['Low']))

# dcb: h = Very low, A_dc = Medium
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Medium'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Medium'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Medium'] & dp_tot['Zero'],            dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Medium'] & dp_tot['Positive small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Medium'] & dp_tot['Positive large'],  dcb['Low']))

# dcb: h = Very low, A_dc = Large
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Large'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Large'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Large'] & dp_tot['Zero'],            dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Large'] & dp_tot['Positive small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Very low'] & A_dc['Large'] & dp_tot['Positive large'],  dcb['Low']))

# dcb: h = Low, A_dc = Small
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Small'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Small'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Small'] & dp_tot['Zero'],            dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Small'] & dp_tot['Positive small'],  dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Small'] & dp_tot['Positive large'],  dcb['High']))

# dcb: h = Low, A_dc = Medium
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Medium'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Medium'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Medium'] & dp_tot['Zero'],            dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Medium'] & dp_tot['Positive small'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Medium'] & dp_tot['Positive large'],  dcb['Medium']))

# dcb: h = Low, A_dc = Large
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Large'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Large'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Large'] & dp_tot['Zero'],            dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Large'] & dp_tot['Positive small'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Low'] & A_dc['Large'] & dp_tot['Positive large'],  dcb['Medium']))

# dcb: h = Medium, A_dc = Small
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Small'] & dp_tot['Negative large'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Small'] & dp_tot['Negative small'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Small'] & dp_tot['Zero'],            dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Small'] & dp_tot['Positive small'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Small'] & dp_tot['Positive large'],  dcb['Critical']))

# dcb: h = Medium, A_dc = Medium
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Medium'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Medium'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Medium'] & dp_tot['Zero'],            dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Medium'] & dp_tot['Positive small'],  dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Medium'] & dp_tot['Positive large'],  dcb['High']))

# dcb: h = Medium, A_dc = Large
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Large'] & dp_tot['Negative large'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Large'] & dp_tot['Negative small'],  dcb['Very low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Large'] & dp_tot['Zero'],            dcb['Low']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Large'] & dp_tot['Positive small'],  dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['Medium'] & A_dc['Large'] & dp_tot['Positive large'],  dcb['High']))

# dcb: h = High, A_dc = Small
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Small'] & dp_tot['Negative large'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Small'] & dp_tot['Negative small'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Small'] & dp_tot['Zero'],            dcb['High']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Small'] & dp_tot['Positive small'],  dcb['Critical']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Small'] & dp_tot['Positive large'],  dcb['Critical']))

# dcb: h = High, A_dc = Medium
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Medium'] & dp_tot['Negative large'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Medium'] & dp_tot['Negative small'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Medium'] & dp_tot['Zero'],            dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Medium'] & dp_tot['Positive small'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Medium'] & dp_tot['Positive large'],  dcb['Critical']))

# dcb: h = High, A_dc = Large
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Large'] & dp_tot['Negative large'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Large'] & dp_tot['Negative small'],  dcb['Low']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Large'] & dp_tot['Zero'],            dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Large'] & dp_tot['Positive small'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['High'] & A_dc['Large'] & dp_tot['Positive large'],  dcb['Critical']))

# dcb: h = Very high, A_dc = Small
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Small'] & dp_tot['Negative large'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Small'] & dp_tot['Negative small'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Small'] & dp_tot['Zero'],            dcb['Critical']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Small'] & dp_tot['Positive small'],  dcb['Critical']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Small'] & dp_tot['Positive large'],  dcb['Critical']))

# dcb: h = Very high, A_dc = Medium
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Medium'] & dp_tot['Negative large'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Medium'] & dp_tot['Negative small'],  dcb['High']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Medium'] & dp_tot['Zero'],            dcb['High']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Medium'] & dp_tot['Positive small'],  dcb['Critical']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Medium'] & dp_tot['Positive large'],  dcb['Critical']))

# dcb: h = Very high, A_dc = Large
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Large'] & dp_tot['Negative large'],  dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Large'] & dp_tot['Negative small'],  dcb['Medium']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Large'] & dp_tot['Zero'],            dcb['High']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Large'] & dp_tot['Positive small'],  dcb['Critical']))
rules_dcb.append(ctrl.Rule(h['Very high'] & A_dc['Large'] & dp_tot['Positive large'],  dcb['Critical']))




# SubSystem 5: Flooding (flood)
# Flooding occurs when downcomer backup is high and pressure drop is high.

rules_flood = []

# flood: dcb_in = Very low
rules_flood.append(ctrl.Rule(dcb_in['Very low'] & dp_tot['Negative large'], flood['None']))
rules_flood.append(ctrl.Rule(dcb_in['Very low'] & dp_tot['Negative small'], flood['None']))
rules_flood.append(ctrl.Rule(dcb_in['Very low'] & dp_tot['Zero'],           flood['Incipient']))
rules_flood.append(ctrl.Rule(dcb_in['Very low'] & dp_tot['Positive small'], flood['Light']))
rules_flood.append(ctrl.Rule(dcb_in['Very low'] & dp_tot['Positive large'], flood['Moderate']))

# flood: dcb_in = Low
rules_flood.append(ctrl.Rule(dcb_in['Low'] & dp_tot['Negative large'], flood['None']))
rules_flood.append(ctrl.Rule(dcb_in['Low'] & dp_tot['Negative small'], flood['Incipient']))
rules_flood.append(ctrl.Rule(dcb_in['Low'] & dp_tot['Zero'],           flood['Light']))
rules_flood.append(ctrl.Rule(dcb_in['Low'] & dp_tot['Positive small'], flood['Moderate']))
rules_flood.append(ctrl.Rule(dcb_in['Low'] & dp_tot['Positive large'], flood['Full']))

# flood: dcb_in = Medium
rules_flood.append(ctrl.Rule(dcb_in['Medium'] & dp_tot['Negative large'], flood['Incipient']))
rules_flood.append(ctrl.Rule(dcb_in['Medium'] & dp_tot['Negative small'], flood['Light']))
rules_flood.append(ctrl.Rule(dcb_in['Medium'] & dp_tot['Zero'],           flood['Moderate']))
rules_flood.append(ctrl.Rule(dcb_in['Medium'] & dp_tot['Positive small'], flood['Full']))
rules_flood.append(ctrl.Rule(dcb_in['Medium'] & dp_tot['Positive large'], flood['Full']))

# flood: dcb_in = High
rules_flood.append(ctrl.Rule(dcb_in['High'] & dp_tot['Negative large'], flood['Light']))
rules_flood.append(ctrl.Rule(dcb_in['High'] & dp_tot['Negative small'], flood['Moderate']))
rules_flood.append(ctrl.Rule(dcb_in['High'] & dp_tot['Zero'],           flood['Full']))
rules_flood.append(ctrl.Rule(dcb_in['High'] & dp_tot['Positive small'], flood['Full']))
rules_flood.append(ctrl.Rule(dcb_in['High'] & dp_tot['Positive large'], flood['Full']))

# flood: dcb_in = Critical
rules_flood.append(ctrl.Rule(dcb_in['Critical'] & dp_tot['Negative large'], flood['Moderate']))
rules_flood.append(ctrl.Rule(dcb_in['Critical'] & dp_tot['Negative small'], flood['Full']))
rules_flood.append(ctrl.Rule(dcb_in['Critical'] & dp_tot['Zero'],           flood['Full']))
rules_flood.append(ctrl.Rule(dcb_in['Critical'] & dp_tot['Positive small'], flood['Full']))
rules_flood.append(ctrl.Rule(dcb_in['Critical'] & dp_tot['Positive large'], flood['Full']))




# Subsystem 6: Froth Performance (aer, eff, stab, foam, ripple)
# Calculates aeration (aer), efficiency (eff), stability (stab),
# foaming (foam), and ripple (ripple) based on hydraulic and physical properties.

rules_froth = []


# Aeration (aer) – based on h and dp_tot

# aer: h = Very low
rules_froth.append(ctrl.Rule(h['Very low'] & dp_tot['Negative large'], aer['Very low']))
rules_froth.append(ctrl.Rule(h['Very low'] & dp_tot['Negative small'], aer['Very low']))
rules_froth.append(ctrl.Rule(h['Very low'] & dp_tot['Zero'],           aer['Low']))
rules_froth.append(ctrl.Rule(h['Very low'] & dp_tot['Positive small'], aer['Low']))
rules_froth.append(ctrl.Rule(h['Very low'] & dp_tot['Positive large'], aer['Medium']))

# aer: h = Low
rules_froth.append(ctrl.Rule(h['Low'] & dp_tot['Negative large'], aer['Very low']))
rules_froth.append(ctrl.Rule(h['Low'] & dp_tot['Negative small'], aer['Low']))
rules_froth.append(ctrl.Rule(h['Low'] & dp_tot['Zero'],           aer['Medium']))
rules_froth.append(ctrl.Rule(h['Low'] & dp_tot['Positive small'], aer['High']))
rules_froth.append(ctrl.Rule(h['Low'] & dp_tot['Positive large'], aer['High']))

# aer: h = Medium
rules_froth.append(ctrl.Rule(h['Medium'] & dp_tot['Negative large'], aer['Low']))
rules_froth.append(ctrl.Rule(h['Medium'] & dp_tot['Negative small'], aer['Medium']))
rules_froth.append(ctrl.Rule(h['Medium'] & dp_tot['Zero'],           aer['High']))
rules_froth.append(ctrl.Rule(h['Medium'] & dp_tot['Positive small'], aer['Very high']))
rules_froth.append(ctrl.Rule(h['Medium'] & dp_tot['Positive large'], aer['Very high']))

# aer: h = High
rules_froth.append(ctrl.Rule(h['High'] & dp_tot['Negative large'], aer['Medium']))
rules_froth.append(ctrl.Rule(h['High'] & dp_tot['Negative small'], aer['High']))
rules_froth.append(ctrl.Rule(h['High'] & dp_tot['Zero'],           aer['Very high']))
rules_froth.append(ctrl.Rule(h['High'] & dp_tot['Positive small'], aer['Very high']))
rules_froth.append(ctrl.Rule(h['High'] & dp_tot['Positive large'], aer['Very high']))

# aer: h = Very high
rules_froth.append(ctrl.Rule(h['Very high'] & dp_tot['Negative large'], aer['High']))
rules_froth.append(ctrl.Rule(h['Very high'] & dp_tot['Negative small'], aer['Very high']))
rules_froth.append(ctrl.Rule(h['Very high'] & dp_tot['Zero'],           aer['Very high']))
rules_froth.append(ctrl.Rule(h['Very high'] & dp_tot['Positive small'], aer['Very high']))
rules_froth.append(ctrl.Rule(h['Very high'] & dp_tot['Positive large'], aer['Very high']))

# Efficiency (eff) based on aer_in, weep_level and flood_level

# eff: aer_in = Very low, weep_level = None
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['None']    & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['None']    & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['None']    & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['None']    & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['None']    & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Very low, weep_level = Low
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Low']     & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Low']     & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Low']     & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Low']     & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Low']     & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Very low, weep_level = Moderate
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Moderate'] & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Moderate'] & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Moderate'] & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Moderate'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Moderate'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Very low, weep_level = High
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['High']     & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['High']     & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['High']     & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['High']     & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['High']     & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Very low, weep_level = Severe
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Severe']   & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Severe']   & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Severe']   & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Severe']   & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Very low'] & weep_level['Severe']   & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Low, weep_level = None
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['None'] & flood_level['None'],       eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['None'] & flood_level['Incipient'],  eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['None'] & flood_level['Light'],      eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['None'] & flood_level['Moderate'],   eff['Poor']))   
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['None'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Low, weep_level = Low
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Low'] & flood_level['None'],       eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Low'] & flood_level['Incipient'],  eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Low'] & flood_level['Light'],      eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Low'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Low'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Low, weep_level = Moderate
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Moderate'] & flood_level['None'],       eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Moderate'] & flood_level['Incipient'],  eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Moderate'] & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Moderate'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Moderate'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Low, weep_level = High
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['High'] & flood_level['None'],       eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['High'] & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['High'] & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['High'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['High'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Low, weep_level = Severe
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Severe'] & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Severe'] & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Severe'] & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Severe'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Low'] & weep_level['Severe'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Medium, weep_level = None
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['None'] & flood_level['None'],       eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['None'] & flood_level['Incipient'],  eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['None'] & flood_level['Light'],      eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['None'] & flood_level['Moderate'],   eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['None'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Medium, weep_level = Low
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Low'] & flood_level['None'],       eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Low'] & flood_level['Incipient'],  eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Low'] & flood_level['Light'],      eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Low'] & flood_level['Moderate'],   eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Low'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Medium, weep_level = Moderate
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Moderate'] & flood_level['None'],       eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Moderate'] & flood_level['Incipient'],  eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Moderate'] & flood_level['Light'],      eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Moderate'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Moderate'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Medium, weep_level = High
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['High'] & flood_level['None'],       eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['High'] & flood_level['Incipient'],  eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['High'] & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['High'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['High'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = Medium, weep_level = Severe
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Severe'] & flood_level['None'],       eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Severe'] & flood_level['Incipient'],  eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Severe'] & flood_level['Light'],      eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Severe'] & flood_level['Moderate'],   eff['Very poor']))
rules_froth.append(ctrl.Rule(aer_in['Medium'] & weep_level['Severe'] & flood_level['Full'],       eff['Very poor']))

# eff: aer_in = High, weep_level = None
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['None'] & flood_level['None'],       eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['None'] & flood_level['Incipient'],  eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['None'] & flood_level['Light'],      eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['None'] & flood_level['Moderate'],   eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['None'] & flood_level['Full'],       eff['Poor']))

# eff: aer_in = High, weep_level = Low
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Low'] & flood_level['None'],       eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Low'] & flood_level['Incipient'],  eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Low'] & flood_level['Light'],      eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Low'] & flood_level['Moderate'],   eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Low'] & flood_level['Full'],       eff['Poor']))

# eff: aer_in = High, weep_level = Moderate
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Moderate'] & flood_level['None'],       eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Moderate'] & flood_level['Incipient'],  eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Moderate'] & flood_level['Light'],      eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Moderate'] & flood_level['Moderate'],   eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Moderate'] & flood_level['Full'],       eff['Poor']))

# eff: aer_in = High, weep_level = High
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['High'] & flood_level['None'],       eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['High'] & flood_level['Incipient'],  eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['High'] & flood_level['Light'],      eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['High'] & flood_level['Moderate'],   eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['High'] & flood_level['Full'],       eff['Poor']))

# eff: aer_in = High, weep_level = Severe
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Severe'] & flood_level['None'],       eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Severe'] & flood_level['Incipient'],  eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Severe'] & flood_level['Light'],      eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Severe'] & flood_level['Moderate'],   eff['Poor']))
rules_froth.append(ctrl.Rule(aer_in['High'] & weep_level['Severe'] & flood_level['Full'],       eff['Poor']))

# eff: aer_in = Very high, weep_level = None
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['None'] & flood_level['None'],       eff['Excellent']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['None'] & flood_level['Incipient'],  eff['Excellent']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['None'] & flood_level['Light'],      eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['None'] & flood_level['Moderate'],   eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['None'] & flood_level['Full'],       eff['Fair']))

# eff: aer_in = Very high, weep_level = Low
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Low'] & flood_level['None'],       eff['Excellent']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Low'] & flood_level['Incipient'],  eff['Excellent']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Low'] & flood_level['Light'],      eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Low'] & flood_level['Moderate'],   eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Low'] & flood_level['Full'],       eff['Fair']))

# eff: aer_in = Very high, weep_level = Moderate
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Moderate'] & flood_level['None'],       eff['Excellent']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Moderate'] & flood_level['Incipient'],  eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Moderate'] & flood_level['Light'],      eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Moderate'] & flood_level['Moderate'],   eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Moderate'] & flood_level['Full'],       eff['Fair']))

# eff: aer_in = Very high, weep_level = High
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['High'] & flood_level['None'],       eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['High'] & flood_level['Incipient'],  eff['Good']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['High'] & flood_level['Light'],      eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['High'] & flood_level['Moderate'],   eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['High'] & flood_level['Full'],       eff['Fair']))

# eff: aer_in = Very high, weep_level = Severe
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Severe'] & flood_level['None'],       eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Severe'] & flood_level['Incipient'],  eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Severe'] & flood_level['Light'],      eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Severe'] & flood_level['Moderate'],   eff['Fair']))
rules_froth.append(ctrl.Rule(aer_in['Very high'] & weep_level['Severe'] & flood_level['Full'],       eff['Fair']))


# Stability (stab) based on dp_tot,  h and  pos

# stab: pos = Center, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Very low'] & pos['Center'], stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Low'] & pos['Center'],      stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Medium'] & pos['Center'],   stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['High'] & pos['Center'],     stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Very high'] & pos['Center'],stab['Chaotic']))

# stab: pos = Center, dp_tot = Negative Small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Very low'] & pos['Center'], stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Low'] & pos['Center'],      stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Medium'] & pos['Center'],   stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['High'] & pos['Center'],     stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Very high'] & pos['Center'],stab['Oscillatory']))

# stab: pos = Center, dp_tot = Zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Very low'] & pos['Center'], stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Low'] & pos['Center'],      stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Medium'] & pos['Center'],   stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['High'] & pos['Center'],     stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Very high'] & pos['Center'],stab['Mildly oscillatory']))

# stab: pos = Center, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Very low'] & pos['Center'], stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Low'] & pos['Center'],      stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Medium'] & pos['Center'],   stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['High'] & pos['Center'],     stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Very high'] & pos['Center'],stab['Stable']))

# stab: pos = Center, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Very low'] & pos['Center'], stab['Chaotic']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Low'] & pos['Center'],      stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Medium'] & pos['Center'],   stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['High'] & pos['Center'],     stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Very high'] & pos['Center'],stab['Oscillatory']))

# stab: pos = Upslope, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Very low'] & pos['Upslope'], stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Low'] & pos['Upslope'],      stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Medium'] & pos['Upslope'],   stab['Chaotic']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['High'] & pos['Upslope'],     stab['Chaotic']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Very high'] & pos['Upslope'],stab['Chaotic']))

# stab: pos = Upslope, dp_tot = Negative small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Very low'] & pos['Upslope'], stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Low'] & pos['Upslope'],      stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Medium'] & pos['Upslope'],   stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['High'] & pos['Upslope'],     stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Very high'] & pos['Upslope'],stab['Highly oscillatory']))

# stab: pos = Upslope, dp_tot = Zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Very low'] & pos['Upslope'], stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Low'] & pos['Upslope'],      stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Medium'] & pos['Upslope'],   stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['High'] & pos['Upslope'],     stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Very high'] & pos['Upslope'],stab['Oscillatory']))

# stab: pos = Upslope, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Very low'] & pos['Upslope'], stab['Chaotic']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Low'] & pos['Upslope'],      stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Medium'] & pos['Upslope'],   stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['High'] & pos['Upslope'],     stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Very high'] & pos['Upslope'],stab['Mildly oscillatory']))

# stab: pos = Upslope, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Very low'] & pos['Upslope'], stab['Chaotic']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Low'] & pos['Upslope'],      stab['Chaotic']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Medium'] & pos['Upslope'],   stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['High'] & pos['Upslope'],     stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Very high'] & pos['Upslope'],stab['Oscillatory']))

# stab: pos = Downslope, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Very low'] & pos['Downslope'], stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Low'] & pos['Downslope'],      stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Medium'] & pos['Downslope'],   stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['High'] & pos['Downslope'],     stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & h['Very high'] & pos['Downslope'],stab['Oscillatory']))

# stab: pos = Downslope, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Very low'] & pos['Downslope'], stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Low'] & pos['Downslope'],      stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Medium'] & pos['Downslope'],   stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['High'] & pos['Downslope'],     stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & h['Very high'] & pos['Downslope'],stab['Mildly oscillatory']))

# stab: pos = Downslope, dp_tot = Zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Very low'] & pos['Downslope'], stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Low'] & pos['Downslope'],      stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Medium'] & pos['Downslope'],   stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['High'] & pos['Downslope'],     stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & h['Very high'] & pos['Downslope'],stab['Mildly oscillatory']))

# stab: pos = Downslope, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Very low'] & pos['Downslope'], stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Low'] & pos['Downslope'],      stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Medium'] & pos['Downslope'],   stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['High'] & pos['Downslope'],     stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & h['Very high'] & pos['Downslope'],stab['Mildly oscillatory']))

# stab: pos = Downslope, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Very low'] & pos['Downslope'], stab['Highly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Low'] & pos['Downslope'],      stab['Oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Medium'] & pos['Downslope'],   stab['Mildly oscillatory']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['High'] & pos['Downslope'],     stab['Stable']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & h['Very high'] & pos['Downslope'],stab['Stable']))


# Foaming (foam) based on  muL, sigma and dp_tot

# foam: dp_tot = Positive large, mul = Very low
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very low'] & dp_tot['Positive large'], foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Low'] & dp_tot['Positive large'],      foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Medium'] & dp_tot['Positive large'],   foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['High'] & dp_tot['Positive large'],     foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very high'] & dp_tot['Positive large'],foam['Low']))

# foam: dp_tot = Positive large, mul = low
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very low'] & dp_tot['Positive large'], foam['High']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Low'] & dp_tot['Positive large'],      foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Medium'] & dp_tot['Positive large'],   foam['Low']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['High'] & dp_tot['Positive large'],     foam['Low']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very high'] & dp_tot['Positive large'],foam['Low']))

# foam: dp_tot = Positive large, mul = Medium
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very low'] & dp_tot['Positive large'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Low'] & dp_tot['Positive large'],      foam['High']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Medium'] & dp_tot['Positive large'],   foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['High'] & dp_tot['Positive large'],     foam['Low']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very high'] & dp_tot['Positive large'],foam['Low']))

# foam: dp_tot = Positive large, mul = High
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very low'] & dp_tot['Positive large'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Low'] & dp_tot['Positive large'],      foam['Severe']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Medium'] & dp_tot['Positive large'],   foam['High']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['High'] & dp_tot['Positive large'],     foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very high'] & dp_tot['Positive large'],foam['Moderate']))

# foam: dp_tot = Positive large, mul = Very high
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very low'] & dp_tot['Positive large'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Low'] & dp_tot['Positive large'],      foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Medium'] & dp_tot['Positive large'],   foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['High'] & dp_tot['Positive large'],     foam['High']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very high'] & dp_tot['Positive large'],foam['Moderate']))

# foam: dp_tot = Positive small, mul = Very low
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very low'] & dp_tot['Positive small'], foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Low'] & dp_tot['Positive small'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Medium'] & dp_tot['Positive small'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['High'] & dp_tot['Positive small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very high'] & dp_tot['Positive small'],foam['None']))

# foam: dp_tot = Positive small, mul = Low
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very low'] & dp_tot['Positive small'], foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Low'] & dp_tot['Positive small'],      foam['Low']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Medium'] & dp_tot['Positive small'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['High'] & dp_tot['Positive small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very high'] & dp_tot['Positive small'],foam['None']))

# foam: dp_tot = Positive small, mul = Medium
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very low'] & dp_tot['Positive small'], foam['High']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Low'] & dp_tot['Positive small'],      foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Medium'] & dp_tot['Positive small'],   foam['Low']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['High'] & dp_tot['Positive small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very high'] & dp_tot['Positive small'],foam['None']))

# foam: dp_tot = Positive small, mul = High
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very low'] & dp_tot['Positive small'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Low'] & dp_tot['Positive small'],      foam['High']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Medium'] & dp_tot['Positive small'],   foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['High'] & dp_tot['Positive small'],     foam['Low']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very high'] & dp_tot['Positive small'],foam['Low']))

# foam: dp_tot = Positive small, mul = Very high
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very low'] & dp_tot['Positive small'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Low'] & dp_tot['Positive small'],      foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Medium'] & dp_tot['Positive small'],   foam['High']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['High'] & dp_tot['Positive small'],     foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very high'] & dp_tot['Positive small'],foam['Low']))

# foam: dp_tot = Zero, mul = Very low
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very low'] & dp_tot['Zero'], foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Low'] & dp_tot['Zero'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Medium'] & dp_tot['Zero'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['High'] & dp_tot['Zero'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very high'] & dp_tot['Zero'],foam['None']))

# foam: dp_tot = Zero, mul = Low
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very low'] & dp_tot['Zero'], foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Low'] & dp_tot['Zero'],      foam['Low']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Medium'] & dp_tot['Zero'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['High'] & dp_tot['Zero'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very high'] & dp_tot['Zero'],foam['None']))

# foam: dp_tot = Zero, mul = Medium
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very low'] & dp_tot['Zero'], foam['High']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Low'] & dp_tot['Zero'],      foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Medium'] & dp_tot['Zero'],   foam['Low']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['High'] & dp_tot['Zero'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very high'] & dp_tot['Zero'],foam['None']))

# foam: dp_tot = Zero, mul = High
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very low'] & dp_tot['Zero'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Low'] & dp_tot['Zero'],      foam['High']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Medium'] & dp_tot['Zero'],   foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['High'] & dp_tot['Zero'],     foam['Low']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very high'] & dp_tot['Zero'],foam['Low']))

# foam: dp_tot = Zero, mul = Very high
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very low'] & dp_tot['Zero'], foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Low'] & dp_tot['Zero'],      foam['Severe']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Medium'] & dp_tot['Zero'],   foam['High']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['High'] & dp_tot['Zero'],     foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very high'] & dp_tot['Zero'],foam['Low']))

# foam: dp_tot = Negative small, mul = Very low
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very low'] & dp_tot['Negative small'], foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Low'] & dp_tot['Negative small'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Medium'] & dp_tot['Negative small'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['High'] & dp_tot['Negative small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very high'] & dp_tot['Negative small'],foam['None']))

# foam: dp_tot = Negative small, mul = Low
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very low'] & dp_tot['Negative small'], foam['Low']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Low'] & dp_tot['Negative small'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Medium'] & dp_tot['Negative small'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['High'] & dp_tot['Negative small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very high'] & dp_tot['Negative small'],foam['None']))

# foam: dp_tot = Negative small, mul = Medium
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very low'] & dp_tot['Negative small'], foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Low'] & dp_tot['Negative small'],      foam['Low']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Medium'] & dp_tot['Negative small'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['High'] & dp_tot['Negative small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very high'] & dp_tot['Negative small'],foam['None']))

# foam: dp_tot = Negative small, mul = High
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very low'] & dp_tot['Negative small'], foam['High']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Low'] & dp_tot['Negative small'],      foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Medium'] & dp_tot['Negative small'],   foam['Low']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['High'] & dp_tot['Negative small'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very high'] & dp_tot['Negative small'],foam['None']))

# foam: dp_tot = Negative small, mul = Very high
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very low'] & dp_tot['Negative small'], foam['High']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Low'] & dp_tot['Negative small'],      foam['High']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Medium'] & dp_tot['Negative small'],   foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['High'] & dp_tot['Negative small'],     foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very high'] & dp_tot['Negative small'],foam['None']))

# foam: dp_tot = Negative large, mul = Very low
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very low'] & dp_tot['Negative large'], foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Low'] & dp_tot['Negative large'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Medium'] & dp_tot['Negative large'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['High'] & dp_tot['Negative large'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Very low'] & sigma['Very high'] & dp_tot['Negative large'],foam['None']))

# foam: dp_tot = Negative large, mul = Low
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very low'] & dp_tot['Negative large'], foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Low'] & dp_tot['Negative large'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Medium'] & dp_tot['Negative large'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['High'] & dp_tot['Negative large'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Low'] & sigma['Very high'] & dp_tot['Negative large'],foam['None']))

# foam: dp_tot = Negative large, mul = Medium
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very low'] & dp_tot['Negative large'], foam['Low']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Low'] & dp_tot['Negative large'],      foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Medium'] & dp_tot['Negative large'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['High'] & dp_tot['Negative large'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Medium'] & sigma['Very high'] & dp_tot['Negative large'],foam['None']))

# foam: dp_tot = Negative large, mul = High
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very low'] & dp_tot['Negative large'], foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Low'] & dp_tot['Negative large'],      foam['Low']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Medium'] & dp_tot['Negative large'],   foam['None']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['High'] & dp_tot['Negative large'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['High'] & sigma['Very high'] & dp_tot['Negative large'],foam['None']))

# foam: dp_tot = Negative large, mul = Very high
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very low'] & dp_tot['Negative large'], foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Low'] & dp_tot['Negative large'],      foam['Moderate']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Medium'] & dp_tot['Negative large'],   foam['Low']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['High'] & dp_tot['Negative large'],     foam['None']))
rules_froth.append(ctrl.Rule(muL['Very high'] & sigma['Very high'] & dp_tot['Negative large'],foam['None']))

# Ripple based on  dp_tot, theta and h


# ripple: h = Very high, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Flat'] & h['Very high'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Moderate'] & h['Very high'], ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Steep'] & h['Very high'],    ripple['None']))

# ripple: h = Very high, dp_tot = Negative small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Flat'] & h['Very high'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Moderate'] & h['Very high'], ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Steep'] & h['Very high'],    ripple['Low']))

# ripple: h = Very high, dp_tot = Zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Flat'] & h['Very high'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Moderate'] & h['Very high'], ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Steep'] & h['Very high'],    ripple['Low']))

# ripple: h = Very high, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Flat'] & h['Very high'],     ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Moderate'] & h['Very high'], ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Steep'] & h['Very high'],    ripple['Moderate']))

# ripple: h = Very high, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Flat'] & h['Very high'],     ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Moderate'] & h['Very high'], ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Steep'] & h['Very high'],    ripple['High']))

# ripple: h = High, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Flat'] & h['High'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Moderate'] & h['High'], ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Steep'] & h['High'],    ripple['Low']))

# ripple: h = High, dp_tot = Negative small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Flat'] & h['High'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Moderate'] & h['High'], ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Steep'] & h['High'],    ripple['Moderate']))

# ripple: h = High, dp_tot = zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Flat'] & h['High'],     ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Moderate'] & h['High'], ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Steep'] & h['High'],    ripple['High']))

# ripple: h = High, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Flat'] & h['High'],     ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Moderate'] & h['High'], ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Steep'] & h['High'],    ripple['Severe']))

# ripple: h = High, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Flat'] & h['High'],     ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Moderate'] & h['High'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Steep'] & h['High'],    ripple['Severe']))

# ripple: h = Medium, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Flat'] & h['Medium'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Moderate'] & h['Medium'], ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Steep'] & h['Medium'],    ripple['Low']))

# ripple: h = Medium, dp_tot = Negative small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Flat'] & h['Medium'],     ripple['None']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Moderate'] & h['Medium'], ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Steep'] & h['Medium'],    ripple['Moderate']))

# ripple: h = Medium, dp_tot = zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Flat'] & h['Medium'],     ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Moderate'] & h['Medium'], ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Steep'] & h['Medium'],    ripple['High']))

# ripple: h = Medium, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Flat'] & h['Medium'],     ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Moderate'] & h['Medium'], ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Steep'] & h['Medium'],    ripple['Severe']))

# ripple: h = Medium, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Flat'] & h['Medium'],     ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Moderate'] & h['Medium'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Steep'] & h['Medium'],    ripple['Severe']))

# ripple: h = Low, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Flat'] & h['Low'],     ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Moderate'] & h['Low'], ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Steep'] & h['Low'],    ripple['Moderate']))

# ripple: h = Low, dp_tot = Negative small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Flat'] & h['Low'],     ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Moderate'] & h['Low'], ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Steep'] & h['Low'],    ripple['High']))

# ripple: h = Low, dp_tot = zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Flat'] & h['Low'],     ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Moderate'] & h['Low'], ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Steep'] & h['Low'],    ripple['Severe']))

# ripple: h = Low, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Flat'] & h['Low'],     ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Moderate'] & h['Low'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Steep'] & h['Low'],    ripple['Severe']))

# ripple: h = Low, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Flat'] & h['Low'],     ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Moderate'] & h['Low'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Steep'] & h['Low'],    ripple['Severe']))

# ripple: h = Very low, dp_tot = Negative large
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Flat'] & h['Very low'],     ripple['Low']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Moderate'] & h['Very low'], ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Negative large'] & theta['Steep'] & h['Very low'],    ripple['Moderate']))

# ripple: h = Very low, dp_tot = Negative small
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Flat'] & h['Very low'],     ripple['Moderate']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Moderate'] & h['Very low'], ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Negative small'] & theta['Steep'] & h['Very low'],    ripple['Severe']))

# ripple: h = Very low, dp_tot = Zero
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Flat'] & h['Very low'],     ripple['High']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Moderate'] & h['Very low'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Zero'] & theta['Steep'] & h['Very low'],    ripple['Severe']))

# ripple: h = Very low, dp_tot = Positive small
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Flat'] & h['Very low'],     ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Moderate'] & h['Very low'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive small'] & theta['Steep'] & h['Very low'],    ripple['Severe']))

# ripple: h = Very low, dp_tot = Positive large
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Flat'] & h['Very low'],     ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Moderate'] & h['Very low'], ripple['Severe']))
rules_froth.append(ctrl.Rule(dp_tot['Positive large'] & theta['Steep'] & h['Very low'],    ripple['Severe']))




# Subsystem 7: Liquid Inflow / Outflow
# Calculates L_out (liquid outflow), reflux_next, and L_in_next (future flows).

rules_liq_inflow = []

# L_out: Liquid outflow over the weir – based on h, h_w, and weep_level

# L_out: h = Very low, h_w = Low
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Low'] & weep_level['None'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Low'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Low'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Low'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Low'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Very low, h_w = Medium
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Medium'] & weep_level['None'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Medium'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Medium'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Medium'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['Medium'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Very low, h_w = High
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['High'] & weep_level['None'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['High'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['High'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['High'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Very low'] & h_w['High'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Low, h_w = Low
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Low'] & weep_level['None'],     L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Low'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Low'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Low'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Low'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Low, h_w = Medium
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Medium'] & weep_level['None'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Medium'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Medium'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Medium'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['Medium'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Low, h_w = High
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['High'] & weep_level['None'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['High'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['High'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['High'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Low'] & h_w['High'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Medium, h_w = Low
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Low'] & weep_level['None'],     L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Low'] & weep_level['Low'],      L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Low'] & weep_level['Moderate'], L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Low'] & weep_level['High'],     L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Low'] & weep_level['Severe'],   L_out['Low']))

# L_out: h = Medium, h_w = Medium
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Medium'] & weep_level['None'],     L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Medium'] & weep_level['Low'],      L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Medium'] & weep_level['Moderate'], L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Medium'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['Medium'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Medium, h_w = High
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['High'] & weep_level['None'],     L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['High'] & weep_level['Low'],      L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['High'] & weep_level['Moderate'], L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['High'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['Medium'] & h_w['High'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = High, h_w = Low
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Low'] & weep_level['None'],     L_out['Very high']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Low'] & weep_level['Low'],      L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Low'] & weep_level['Moderate'], L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Low'] & weep_level['High'],     L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Low'] & weep_level['Severe'],   L_out['Medium']))

# L_out: h = High, h_w = Medium
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Medium'] & weep_level['None'],     L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Medium'] & weep_level['Low'],      L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Medium'] & weep_level['Moderate'], L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Medium'] & weep_level['High'],     L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['Medium'] & weep_level['Severe'],   L_out['Low']))

# L_out: h = High, h_w = High
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['High'] & weep_level['None'],     L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['High'] & weep_level['Low'],      L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['High'] & weep_level['Moderate'], L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['High'] & weep_level['High'],     L_out['Very low']))
rules_liq_inflow.append(ctrl.Rule(h['High'] & h_w['High'] & weep_level['Severe'],   L_out['Very low']))

# L_out: h = Very high, h_w = Low
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Low'] & weep_level['None'],     L_out['Very high']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Low'] & weep_level['Low'],      L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Low'] & weep_level['Moderate'], L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Low'] & weep_level['High'],     L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Low'] & weep_level['Severe'],   L_out['Medium']))

# L_out: h = Very high, h_w = Medium
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Medium'] & weep_level['None'],     L_out['Very high']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Medium'] & weep_level['Low'],      L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Medium'] & weep_level['Moderate'], L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Medium'] & weep_level['High'],     L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['Medium'] & weep_level['Severe'],   L_out['Medium']))

# L_out: h = Very high, h_w = High
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['High'] & weep_level['None'],     L_out['High']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['High'] & weep_level['Low'],      L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['High'] & weep_level['Moderate'], L_out['Medium']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['High'] & weep_level['High'],     L_out['Low']))
rules_liq_inflow.append(ctrl.Rule(h['Very high'] & h_w['High'] & weep_level['Severe'],   L_out['Low']))


# reflux_next: Future reflux – based on reflux, T_prev, and reflux_prev

# reflux_next: reflux = Very low, T_prev = Very cold
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very cold'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very cold'] & reflux_prev['Low'],      reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very cold'] & reflux_prev['Medium'],   reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very cold'] & reflux_prev['High'],     reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very cold'] & reflux_prev['Very high'],reflux_next['Very low']))

# reflux_next: reflux = Very low, T_prev = Cold
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Cold'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Cold'] & reflux_prev['Low'],      reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Cold'] & reflux_prev['Medium'],   reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Cold'] & reflux_prev['High'],     reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Cold'] & reflux_prev['Very high'],reflux_next['Very low']))

# reflux_next: reflux = Very low, T_prev = Warm
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Warm'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Warm'] & reflux_prev['Low'],      reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Warm'] & reflux_prev['Medium'],   reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Warm'] & reflux_prev['High'],     reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Warm'] & reflux_prev['Very high'],reflux_next['Very low']))

# reflux_next: reflux = Very low, T_prev = Hot
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Hot'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Hot'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Hot'] & reflux_prev['Medium'],   reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Hot'] & reflux_prev['High'],     reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Hot'] & reflux_prev['Very high'],reflux_next['Medium']))

# reflux_next: reflux = Very low, T_prev = Very hot
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very hot'] & reflux_prev['Very low'], reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very hot'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very hot'] & reflux_prev['Medium'],   reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very hot'] & reflux_prev['High'],     reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very low'] & T_prev['Very hot'] & reflux_prev['Very high'],reflux_next['Medium']))

# reflux_next: reflux = Low, T_prev = Very cold
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very cold'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very cold'] & reflux_prev['Low'],      reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very cold'] & reflux_prev['Medium'],   reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very cold'] & reflux_prev['High'],     reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very cold'] & reflux_prev['Very high'],reflux_next['Very low']))

# reflux_next: reflux = Low, T_prev = Cold
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Cold'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Cold'] & reflux_prev['Low'],      reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Cold'] & reflux_prev['Medium'],   reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Cold'] & reflux_prev['High'],     reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Cold'] & reflux_prev['Very high'],reflux_next['Low']))

# reflux_next: reflux = Low, T_prev = Warm
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Warm'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Warm'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Warm'] & reflux_prev['Medium'],   reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Warm'] & reflux_prev['High'],     reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Warm'] & reflux_prev['Very high'],reflux_next['Medium']))

# reflux_next: reflux = Low, T_prev = Hot
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Hot'] & reflux_prev['Very low'], reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Hot'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Hot'] & reflux_prev['Medium'],   reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Hot'] & reflux_prev['High'],     reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Hot'] & reflux_prev['Very high'],reflux_next['High']))

# reflux_next: reflux = Low, T_prev = Very hot
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very hot'] & reflux_prev['Very low'], reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very hot'] & reflux_prev['Low'],      reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very hot'] & reflux_prev['Medium'],   reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very hot'] & reflux_prev['High'],     reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Low'] & T_prev['Very hot'] & reflux_prev['Very high'],reflux_next['High']))

# reflux_next: reflux = Medium, T_prev = Very cold
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very cold'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very cold'] & reflux_prev['Low'],      reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very cold'] & reflux_prev['Medium'],   reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very cold'] & reflux_prev['High'],     reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very cold'] & reflux_prev['Very high'],reflux_next['Low']))

# reflux_next: reflux = Medium, T_prev = Cold
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Cold'] & reflux_prev['Very low'], reflux_next['Very low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Cold'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Cold'] & reflux_prev['Medium'],   reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Cold'] & reflux_prev['High'],     reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Cold'] & reflux_prev['Very high'],reflux_next['Medium']))

# reflux_next: reflux = Medium, T_prev = Warm
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Warm'] & reflux_prev['Very low'], reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Warm'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Warm'] & reflux_prev['Medium'],   reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Warm'] & reflux_prev['High'],     reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Warm'] & reflux_prev['Very high'],reflux_next['High']))

# reflux_next: reflux = Medium, T_prev = Hot
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Hot'] & reflux_prev['Very low'], reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Hot'] & reflux_prev['Low'],      reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Hot'] & reflux_prev['Medium'],   reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Hot'] & reflux_prev['High'],     reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Hot'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = Medium, T_prev = Very hot
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very hot'] & reflux_prev['Very low'], reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very hot'] & reflux_prev['Low'],      reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very hot'] & reflux_prev['Medium'],   reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very hot'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Medium'] & T_prev['Very hot'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = High, T_prev = Very cold
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very cold'] & reflux_prev['Very low'], reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very cold'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very cold'] & reflux_prev['Medium'],   reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very cold'] & reflux_prev['High'],     reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very cold'] & reflux_prev['Very high'],reflux_next['Medium']))

# reflux_next: reflux = High, T_prev = Cold
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Cold'] & reflux_prev['Very low'], reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Cold'] & reflux_prev['Low'],      reflux_next['Low']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Cold'] & reflux_prev['Medium'],   reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Cold'] & reflux_prev['High'],     reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Cold'] & reflux_prev['Very high'],reflux_next['High']))

# reflux_next: reflux = High, T_prev = Warm
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Warm'] & reflux_prev['Very low'], reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Warm'] & reflux_prev['Low'],      reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Warm'] & reflux_prev['Medium'],   reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Warm'] & reflux_prev['High'],     reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Warm'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = High, T_prev = Hot
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Hot'] & reflux_prev['Very low'], reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Hot'] & reflux_prev['Low'],      reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Hot'] & reflux_prev['Medium'],   reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Hot'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Hot'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = High, T_prev = Very hot
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very hot'] & reflux_prev['Very low'], reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very hot'] & reflux_prev['Low'],      reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very hot'] & reflux_prev['Medium'],   reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very hot'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['High'] & T_prev['Very hot'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = Very high, T_prev = Very cold
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very cold'] & reflux_prev['Very low'], reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very cold'] & reflux_prev['Low'],      reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very cold'] & reflux_prev['Medium'],   reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very cold'] & reflux_prev['High'],     reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very cold'] & reflux_prev['Very high'],reflux_next['High']))

# reflux_next: reflux = Very high, T_prev = Cold
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Cold'] & reflux_prev['Very low'], reflux_next['Medium']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Cold'] & reflux_prev['Low'],      reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Cold'] & reflux_prev['Medium'],   reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Cold'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Cold'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = Very high, T_prev = Warm
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Warm'] & reflux_prev['Very low'], reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Warm'] & reflux_prev['Low'],      reflux_next['High']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Warm'] & reflux_prev['Medium'],   reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Warm'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Warm'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = Very high, T_prev = Hot
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Hot'] & reflux_prev['Very low'], reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Hot'] & reflux_prev['Low'],      reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Hot'] & reflux_prev['Medium'],   reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Hot'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Hot'] & reflux_prev['Very high'],reflux_next['Very high']))

# reflux_next: reflux = Very high, T_prev = Very hot
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very hot'] & reflux_prev['Very low'], reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very hot'] & reflux_prev['Low'],      reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very hot'] & reflux_prev['Medium'],   reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very hot'] & reflux_prev['High'],     reflux_next['Very high']))
rules_liq_inflow.append(ctrl.Rule(reflux['Very high'] & T_prev['Very hot'] & reflux_prev['Very high'],reflux_next['Very high']))


# L_in_next: Future liquid inflow  based on L_in, reflux, h, and tray_location

# L_in_next: L_in = Very low, tray_location = top, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Very low"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Low"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Medium"] & tray_location["Top"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["High"] & tray_location["Top"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Very high"] & tray_location["Top"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = top, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Very low"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Low"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Medium"] & tray_location["Top"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["High"] & tray_location["Top"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Very high"] & tray_location["Top"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = top, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Very low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Low"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Medium"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["High"] & tray_location["Top"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Very high"] & tray_location["Top"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = top, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Very low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Medium"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["High"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Very high"] & tray_location["Top"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = top, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Very low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Medium"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["High"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Very high"] & tray_location["Top"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = top, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Very low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Medium"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["High"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Very high"] & tray_location["Top"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = top, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Very low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Low"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Medium"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["High"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Very high"] & tray_location["Top"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = top, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Very low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Medium"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["High"] & tray_location["Top"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Very high"] & tray_location["Top"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = top, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Very low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Medium"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["High"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Very high"] & tray_location["Top"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = top, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["High"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = Medium, tray_location = top, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Very low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["High"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = Medium, tray_location = top, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Very low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Medium"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["High"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Very high"] & tray_location["Top"], L_in_next["Low"]))

# L_in_next: L_in = Medium, tray_location = top, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["High"] & tray_location["Top"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = Medium, tray_location = top, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = Medium, tray_location = top, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = top, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Medium"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Very high"] & tray_location["Top"], L_in_next["High"]))

# L_in_next: L_in = High, tray_location = top, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = top, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = top, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Very high"] & tray_location["Top"], L_in_next["High"]))

# L_in_next: L_in = High, tray_location = top, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Medium"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Very high"] & tray_location["Top"], L_in_next["High"]))

# L_in_next: L_in = Very high, tray_location = top, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Medium"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["High"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Very high"] & tray_location["Top"], L_in_next["Very high"]))

# L_in_next: L_in = Very high, tray_location = top, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Medium"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["High"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Very high"] & tray_location["Top"], L_in_next["High"]))

# L_in_next: L_in = Very high, tray_location = top, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Very high"] & tray_location["Top"], L_in_next["High"]))

# L_in_next: L_in = Very high, tray_location = top, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Low"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Medium"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Very high"] & tray_location["Top"], L_in_next["Medium"]))

# L_in_next: L_in = Very high, tray_location = top, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Very low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Low"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Medium"] & tray_location["Top"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["High"] & tray_location["Top"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Very high"] & tray_location["Top"], L_in_next["High"]))

# L_in_next: L_in = Very low, tray_location = Middle, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Very low"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Low"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Medium"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["High"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Very high"] & tray_location["Middle"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Middle, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Very low"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Low"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Medium"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["High"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Very high"] & tray_location["Middle"], L_in_next["Very low"]))

# L_in_next: L_in = Very low,tray_location = Middle,  reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Very low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Medium"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["High"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Very high"] & tray_location["Middle"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Middle, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Very low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Medium"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["High"] & tray_location["Middle"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Very high"] & tray_location["Middle"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Middle, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Very low"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Low"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Medium"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["High"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Very high"] & tray_location["Middle"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = Middle, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Very low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Medium"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["High"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Very high"] & tray_location["Middle"], L_in_next["Very low"]))

# L_in_next: L_in = Low,tray_location = Middle, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Very low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Low"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Medium"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["High"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Very high"] & tray_location["Middle"], L_in_next["Low"]))

# L_in_next: L_in = Low,tray_location = Middle, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Very low"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Low"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Medium"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["High"] & tray_location["Middle"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Very high"] & tray_location["Middle"], L_in_next["Low"]))

# L_in_next: L_in = Low,tray_location = Middle,  reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Very low"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Low"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Medium"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["High"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Very high"] & tray_location["Middle"], L_in_next["Low"]))

# L_in_next: L_in = Low, tray_location = Middle, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Very low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["High"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = Medium,  tray_location = Middle, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Very low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["High"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = Medium,  tray_location = Middle, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Very low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Medium"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["High"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Very high"] & tray_location["Middle"], L_in_next["Low"]))

# L_in_next: L_in = Medium,  tray_location = Middle, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["High"] & tray_location["Middle"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = Medium,  tray_location = Middle, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = Medium,  tray_location = Middle, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = High,  tray_location = Middle, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Medium"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Very high"] & tray_location["Middle"], L_in_next["High"]))

# L_in_next: L_in = High,  tray_location = Middle, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = High,  tray_location = Middle, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = High,  tray_location = Middle, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Very high"] & tray_location["Middle"], L_in_next["High"]))

# L_in_next: L_in = High,  tray_location = Middle, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Medium"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Very high"] & tray_location["Middle"], L_in_next["High"]))

# L_in_next: L_in = Very high,  tray_location = Middle, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Medium"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["High"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Very high"] & tray_location["Middle"], L_in_next["Very high"]))

# L_in_next: L_in = Very high,  tray_location = Middle, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Medium"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["High"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Very high"] & tray_location["Middle"], L_in_next["High"]))

# L_in_next: L_in = Very high,  tray_location = Middle, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Very high"] & tray_location["Middle"], L_in_next["High"]))

# L_in_next: L_in = Very high,  tray_location = Middle, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Low"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Medium"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Very high"] & tray_location["Middle"], L_in_next["Medium"]))

# L_in_next: L_in = Very high,  tray_location = Middle, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Very low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Low"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Medium"] & tray_location["Middle"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["High"] & tray_location["Middle"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Very high"] & tray_location["Middle"], L_in_next["High"]))

# L_in_next: L_in = Very low, tray_location = Bottom, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Bottom, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Bottom, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Medium"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Bottom, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["High"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Very low, tray_location = Bottom, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Very low"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Low"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Medium"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very low"] & reflux["Very high"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Low, tray_location = Bottom, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Low, tray_location = Bottom, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Low"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Low, tray_location = Bottom, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Very low"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Low"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Medium"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["High"] & tray_location["Bottom"], L_in_next["Very low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Medium"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Low, tray_location = Bottom, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Very low"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Low"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Medium"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["High"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["High"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very low"]))

# L_in_next: L_in = Low, tray_location = Bottom, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Very low"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Low"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Medium"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["High"] & tray_location["Bottom"], L_in_next["Low"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Low"] & reflux["Very high"] & h["Very high"] & tray_location["Bottom"], L_in_next["Low"]))

# L_in_next: L_in = Medium, tray_location = Bottom, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Low"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["High"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Low"]))

# L_in_next: L_in = Medium, tray_location = Bottom, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Low"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["High"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Low"]))

# L_in_next: L_in = Medium, tray_location = Bottom, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Very low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["High"] & tray_location["Bottom"], L_in_next["Medium"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Medium"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = Medium, tray_location = Bottom, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Very low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["High"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = Medium, tray_location = Bottom, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Medium"] & reflux["Very high"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = Bottom, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Very low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = Bottom, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Very low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = Bottom, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Medium"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = High, tray_location = Bottom, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["High"] & h["Very high"] & tray_location["Bottom"], L_in_next["High"]))

# L_in_next: L_in = High, tray_location = Bottom, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["High"] & reflux["Very high"] & h["Very high"] & tray_location["Bottom"], L_in_next["High"]))

# L_in_next: L_in = Very high, tray_location = Bottom, reflux = Very low
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["High"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very low"] & h["Very high"] & tray_location["Bottom"], L_in_next["Very high"]))

# L_in_next: L_in = Very high, tray_location = Bottom, reflux = Low
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["High"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Low"] & h["Very high"] & tray_location["Bottom"], L_in_next["High"]))

# L_in_next: L_in = Very high, tray_location = Bottom, reflux = Medium
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Medium"] & h["Very high"] & tray_location["Bottom"], L_in_next["High"]))

# L_in_next: L_in = Very high, tray_location = Bottom, reflux = High
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Low"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Medium"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["High"] & h["Very high"] & tray_location["Bottom"], L_in_next["Medium"]))

# L_in_next: L_in = Very high, tray_location = Bottom, reflux = Very high
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Very low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Low"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Medium"] & tray_location["Bottom"], L_in_next["Very high"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["High"] & tray_location["Bottom"], L_in_next["High"]))
rules_liq_inflow.append(ctrl.Rule(L_in["Very high"] & reflux["Very high"] & h["Very high"] & tray_location["Bottom"], L_in_next["High"]))






# Subsystem 8: Thermal Dynamics (T_next)
# Calculates future temperature based on current T, previous T and uV.

rules_thermal = []

# T_prev = Very cold, T = Very cold
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very cold'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very cold'] & uV_in['Negative small'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very cold'] & uV_in['Zero'],           T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very cold'] & uV_in['Positive small'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very cold'] & uV_in['Positive large'], T_next['Cold']))

# T_prev = Cold, T = Very cold
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Cold'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Cold'] & uV_in['Negative small'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Cold'] & uV_in['Zero'],           T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Cold'] & uV_in['Positive small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Cold'] & uV_in['Positive large'], T_next['Warm']))

# T_prev = Warm, T = Very cold
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Warm'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Warm'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Warm'] & uV_in['Zero'],           T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Warm'] & uV_in['Positive small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Warm'] & uV_in['Positive large'], T_next['Hot']))

# T_prev = Hot, T = Very cold
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Hot'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Hot'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Hot'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Hot'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Hot'] & uV_in['Positive large'], T_next['Hot']))

# T_prev = Very hot, T = Very cold
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very hot'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very hot'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very hot'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very hot'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very cold'] & T_prev['Very hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very cold, T = Cold
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very cold'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very cold'] & uV_in['Negative small'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very cold'] & uV_in['Zero'],           T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very cold'] & uV_in['Positive small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very cold'] & uV_in['Positive large'], T_next['Cold']))

# T_prev = Cold, T = Cold
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Cold'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Cold'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Cold'] & uV_in['Zero'],           T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Cold'] & uV_in['Positive small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Cold'] & uV_in['Positive large'], T_next['Hot']))

# T_prev = Warm, T = Cold
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Warm'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Warm'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Warm'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Warm'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Warm'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Hot, T = Cold
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Hot'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Hot'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Hot'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Hot'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very hot, T = Cold
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very hot'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very hot'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very hot'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Cold'] & T_prev['Very hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very cold, T = Warm
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very cold'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very cold'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very cold'] & uV_in['Zero'],           T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very cold'] & uV_in['Positive small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very cold'] & uV_in['Positive large'], T_next['Warm']))

# T_prev = Cold, T = Warm
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Cold'] & uV_in['Negative large'], T_next['Very cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Cold'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Cold'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Cold'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Cold'] & uV_in['Positive large'], T_next['Hot']))

# T_prev = Warm, T = Warm
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Warm'] & uV_in['Negative large'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Warm'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Warm'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Warm'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Warm'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Hot, T = Warm
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Hot'] & uV_in['Negative large'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Hot'] & uV_in['Negative small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Hot'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very hot, T = Warm
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very hot'] & uV_in['Negative large'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very hot'] & uV_in['Negative small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very hot'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Warm'] & T_prev['Very hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very cold, T = Hot
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very cold'] & uV_in['Negative large'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very cold'] & uV_in['Negative small'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very cold'] & uV_in['Zero'],           T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very cold'] & uV_in['Positive small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very cold'] & uV_in['Positive large'], T_next['Hot']))

# T_prev = Cold, T = Hot
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Cold'] & uV_in['Negative large'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Cold'] & uV_in['Negative small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Cold'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Cold'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Cold'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Warm, T = Hot
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Warm'] & uV_in['Negative large'], T_next['Cold']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Warm'] & uV_in['Negative small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Warm'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Warm'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Warm'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Hot, T = Hot
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Hot'] & uV_in['Negative large'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Hot'] & uV_in['Negative small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Hot'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very hot, T = Hot
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very hot'] & uV_in['Negative large'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very hot'] & uV_in['Negative small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very hot'] & uV_in['Zero'],           T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Hot'] & T_prev['Very hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very cold, T = Very hot
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very cold'] & uV_in['Negative large'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very cold'] & uV_in['Negative small'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very cold'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very cold'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very cold'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Cold, T = Very hot
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Cold'] & uV_in['Negative large'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Cold'] & uV_in['Negative small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Cold'] & uV_in['Zero'],           T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Cold'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Cold'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Warm, T = Very hot
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Warm'] & uV_in['Negative large'], T_next['Warm']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Warm'] & uV_in['Negative small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Warm'] & uV_in['Zero'],           T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Warm'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Warm'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Hot, T = Very hot
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Hot'] & uV_in['Negative large'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Hot'] & uV_in['Negative small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Hot'] & uV_in['Zero'],           T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Hot'] & uV_in['Positive large'], T_next['Very hot']))

# T_prev = Very hot, T = Very hot
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very hot'] & uV_in['Negative large'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very hot'] & uV_in['Negative small'], T_next['Hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very hot'] & uV_in['Zero'],           T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very hot'] & uV_in['Positive small'], T_next['Very hot']))
rules_thermal.append(ctrl.Rule(T['Very hot'] & T_prev['Very hot'] & uV_in['Positive large'], T_next['Very hot']))



# Subsystem 9: Update Physical Properties (rhoV_next, muL_next, sigma_next, muV_next)

rules_props = []


# rhoV_next based on rhoV, rhoV_perv and T

# rhoV_next: rhoV = Very low, T = Very cold
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very low'] & T['Very cold'], rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Low'] & T['Very cold'],      rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Medium'] & T['Very cold'],   rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['High'] & T['Very cold'],     rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very high'] & T['Very cold'],rhoV_next['Low']))

# rhoV_next: rhoV = Very low, T = Cold
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very low'] & T['Cold'], rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Low'] & T['Cold'],      rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Medium'] & T['Cold'],   rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['High'] & T['Cold'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very high'] & T['Cold'],rhoV_next['Very low']))

# rhoV_next: rhoV = Very low, T = Warm
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very low'] & T['Warm'], rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Low'] & T['Warm'],      rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Medium'] & T['Warm'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['High'] & T['Warm'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very high'] & T['Warm'],rhoV_next['Very low']))

# rhoV_next: rhoV = Very low, T = Hot
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very low'] & T['Hot'], rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Low'] & T['Hot'],      rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Medium'] & T['Hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['High'] & T['Hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very high'] & T['Hot'],rhoV_next['Very low']))

# rhoV_next: rhoV = Very low, T = Very hot
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very low'] & T['Very hot'], rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Low'] & T['Very hot'],      rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Medium'] & T['Very hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['High'] & T['Very hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Very low'] & rhoV_prev['Very high'] & T['Very hot'],rhoV_next['Very low']))


# rhoV_next: rhoV = Low, T = Very cold
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very low'] & T['Very cold'], rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Low'] & T['Very cold'],      rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Medium'] & T['Very cold'],   rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['High'] & T['Very cold'],     rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very high'] & T['Very cold'],rhoV_next['Medium']))

# rhoV_next: rhoV = Low, T = Cold
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very low'] & T['Cold'], rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Low'] & T['Cold'],      rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Medium'] & T['Cold'],   rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['High'] & T['Cold'],     rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very high'] & T['Cold'],rhoV_next['Low']))

# rhoV_next: rhoV = Low, T = Warm
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very low'] & T['Warm'], rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Low'] & T['Warm'],      rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Medium'] & T['Warm'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['High'] & T['Warm'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very high'] & T['Warm'],rhoV_next['Very low']))

# rhoV_next: rhoV = Low, T = Hot
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very low'] & T['Hot'], rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Low'] & T['Hot'],      rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Medium'] & T['Hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['High'] & T['Hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very high'] & T['Hot'],rhoV_next['Very low']))

# rhoV_next: rhoV = Low, T = Very hot
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very low'] & T['Very hot'], rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Low'] & T['Very hot'],      rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Medium'] & T['Very hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['High'] & T['Very hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Low'] & rhoV_prev['Very high'] & T['Very hot'],rhoV_next['Very low']))

# rhoV_next: rhoV = Medium, T = Very cold
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very low'] & T['Very cold'], rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Low'] & T['Very cold'],      rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Medium'] & T['Very cold'],   rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['High'] & T['Very cold'],     rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very high'] & T['Very cold'],rhoV_next['High']))

# rhoV_next: rhoV = Medium, T = Cold
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very low'] & T['Cold'], rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Low'] & T['Cold'],      rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Medium'] & T['Cold'],   rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['High'] & T['Cold'],     rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very high'] & T['Cold'],rhoV_next['Medium']))

# rhoV_next: rhoV = Medium, T = Warm
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very low'] & T['Warm'], rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Low'] & T['Warm'],      rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Medium'] & T['Warm'],   rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['High'] & T['Warm'],     rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very high'] & T['Warm'],rhoV_next['Low']))

# rhoV_next: rhoV = Medium, T = Hot
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very low'] & T['Hot'], rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Low'] & T['Hot'],      rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Medium'] & T['Hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['High'] & T['Hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very high'] & T['Hot'],rhoV_next['Very low']))

# rhoV_next: rhoV = Medium, T = Very hot
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very low'] & T['Very hot'], rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Low'] & T['Very hot'],      rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Medium'] & T['Very hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['High'] & T['Very hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['Medium'] & rhoV_prev['Very high'] & T['Very hot'],rhoV_next['Very low']))

# rhoV_next: rhoV = High, T = Very cold
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very low'] & T['Very cold'], rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Low'] & T['Very cold'],      rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Medium'] & T['Very cold'],   rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['High'] & T['Very cold'],     rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very high'] & T['Very cold'],rhoV_next['Very high']))

# rhoV_next: rhoV = High, T = Cold
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very low'] & T['Cold'], rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Low'] & T['Cold'],      rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Medium'] & T['Cold'],   rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['High'] & T['Cold'],     rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very high'] & T['Cold'],rhoV_next['High']))

# rhoV_next: rhoV = High, T = Warm
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very low'] & T['Warm'], rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Low'] & T['Warm'],      rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Medium'] & T['Warm'],   rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['High'] & T['Warm'],     rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very high'] & T['Warm'],rhoV_next['Medium']))

# rhoV_next: rhoV = High, T = Hot
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very low'] & T['Hot'], rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Low'] & T['Hot'],      rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Medium'] & T['Hot'],   rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['High'] & T['Hot'],     rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very high'] & T['Hot'],rhoV_next['Low']))

# rhoV_next: rhoV = High, T = Very hot
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very low'] & T['Very hot'], rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Low'] & T['Very hot'],      rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Medium'] & T['Very hot'],   rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['High'] & T['Very hot'],     rhoV_next['Very low']))
rules_props.append(ctrl.Rule(rhoV['High'] & rhoV_prev['Very high'] & T['Very hot'],rhoV_next['Very low']))


# rhoV_next: rhoV = Very high, T = Very cold
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very low'] & T['Very cold'], rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Low'] & T['Very cold'],      rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Medium'] & T['Very cold'],   rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['High'] & T['Very cold'],     rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very high'] & T['Very cold'],rhoV_next['Very high']))

# rhoV_next: rhoV = Very high, T = Cold
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very low'] & T['Cold'], rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Low'] & T['Cold'],      rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Medium'] & T['Cold'],   rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['High'] & T['Cold'],     rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very high'] & T['Cold'],rhoV_next['Very high']))

# rhoV_next: rhoV = Very high, T = Warm
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very low'] & T['Warm'], rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Low'] & T['Warm'],      rhoV_next['Very high']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Medium'] & T['Warm'],   rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['High'] & T['Warm'],     rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very high'] & T['Warm'],rhoV_next['High']))

# rhoV_next: rhoV = Very high, T = Hot
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very low'] & T['Hot'], rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Low'] & T['Hot'],      rhoV_next['High']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Medium'] & T['Hot'],   rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['High'] & T['Hot'],     rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very high'] & T['Hot'],rhoV_next['Medium']))

# rhoV_next: rhoV = Very high, T = Very hot
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very low'] & T['Very hot'], rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Low'] & T['Very hot'],      rhoV_next['Medium']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Medium'] & T['Very hot'],   rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['High'] & T['Very hot'],     rhoV_next['Low']))
rules_props.append(ctrl.Rule(rhoV['Very high'] & rhoV_prev['Very high'] & T['Very hot'],rhoV_next['Low']))



# muL_next based on mul, mul_prev and T

# muL_next: muL = Very low, T = Very cold
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very low'] & T['Very cold'], muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Low'] & T['Very cold'],      muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Medium'] & T['Very cold'],   muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['High'] & T['Very cold'],     muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very high'] & T['Very cold'],muL_next['Low']))

# muL_next: muL = Very low, T = Cold
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very low'] & T['Cold'], muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Low'] & T['Cold'],      muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Medium'] & T['Cold'],   muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['High'] & T['Cold'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very high'] & T['Cold'],muL_next['Very low']))

# muL_next: muL = Very low, T = Warm
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very low'] & T['Warm'], muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Low'] & T['Warm'],      muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Medium'] & T['Warm'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['High'] & T['Warm'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very high'] & T['Warm'],muL_next['Very low']))

# muL_next: muL = Very low, T = Hot
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very low'] & T['Hot'], muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Low'] & T['Hot'],      muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Medium'] & T['Hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['High'] & T['Hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very high'] & T['Hot'],muL_next['Very low']))

# muL_next: muL = Very low, T = Very hot
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very low'] & T['Very hot'], muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Low'] & T['Very hot'],      muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Medium'] & T['Very hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['High'] & T['Very hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Very low'] & muL_prev['Very high'] & T['Very hot'],muL_next['Very low']))


# muL_next: muL = Low, T = Very cold
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very low'] & T['Very cold'], muL_next['High']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Low'] & T['Very cold'],      muL_next['High']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Medium'] & T['Very cold'],   muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['High'] & T['Very cold'],     muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very high'] & T['Very cold'],muL_next['Medium']))

# muL_next: muL = Low, T = Cold
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very low'] & T['Cold'], muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Low'] & T['Cold'],      muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Medium'] & T['Cold'],   muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['High'] & T['Cold'],     muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very high'] & T['Cold'],muL_next['Low']))

# muL_next: muL = Low, T = Warm
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very low'] & T['Warm'], muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Low'] & T['Warm'],      muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Medium'] & T['Warm'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['High'] & T['Warm'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very high'] & T['Warm'],muL_next['Very low']))

# muL_next: muL = Low, T = Hot
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very low'] & T['Hot'], muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Low'] & T['Hot'],      muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Medium'] & T['Hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['High'] & T['Hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very high'] & T['Hot'],muL_next['Very low']))

# muL_next: muL = Low, T = Very hot
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very low'] & T['Very hot'], muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Low'] & T['Very hot'],      muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Medium'] & T['Very hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['High'] & T['Very hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Low'] & muL_prev['Very high'] & T['Very hot'],muL_next['Very low']))


# muL_next: muL = Medium, T = Very cold
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very low'] & T['Very cold'], muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Low'] & T['Very cold'],      muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Medium'] & T['Very cold'],   muL_next['High']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['High'] & T['Very cold'],     muL_next['High']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very high'] & T['Very cold'],muL_next['High']))

# muL_next: muL = Medium, T = Cold
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very low'] & T['Cold'], muL_next['High']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Low'] & T['Cold'],      muL_next['High']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Medium'] & T['Cold'],   muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['High'] & T['Cold'],     muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very high'] & T['Cold'],muL_next['Medium']))

# muL_next: muL = Medium, T = Warm
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very low'] & T['Warm'], muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Low'] & T['Warm'],      muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Medium'] & T['Warm'],   muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['High'] & T['Warm'],     muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very high'] & T['Warm'],muL_next['Low']))

# muL_next: muL = Medium, T = Hot
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very low'] & T['Hot'], muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Low'] & T['Hot'],      muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Medium'] & T['Hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['High'] & T['Hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very high'] & T['Hot'],muL_next['Very low']))

# muL_next: muL = Medium, T = Very hot
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very low'] & T['Very hot'], muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Low'] & T['Very hot'],      muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Medium'] & T['Very hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['High'] & T['Very hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['Medium'] & muL_prev['Very high'] & T['Very hot'],muL_next['Very low']))


# muL_next: muL = High, T = Very cold
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very low'] & T['Very cold'], muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Low'] & T['Very cold'],      muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Medium'] & T['Very cold'],   muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['High'] & T['Very cold'],     muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very high'] & T['Very cold'],muL_next['Very high']))

# muL_next: muL = High, T = Cold
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very low'] & T['Cold'], muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Low'] & T['Cold'],      muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Medium'] & T['Cold'],   muL_next['High']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['High'] & T['Cold'],     muL_next['High']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very high'] & T['Cold'],muL_next['High']))

# muL_next: muL = High, T = Warm
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very low'] & T['Warm'], muL_next['High']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Low'] & T['Warm'],      muL_next['High']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Medium'] & T['Warm'],   muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['High'] & T['Warm'],     muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very high'] & T['Warm'],muL_next['Medium']))

# muL_next: muL = High, T = Hot
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very low'] & T['Hot'], muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Low'] & T['Hot'],      muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Medium'] & T['Hot'],   muL_next['Low']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['High'] & T['Hot'],     muL_next['Low']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very high'] & T['Hot'],muL_next['Low']))

# muL_next: muL = High, T = Very hot
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very low'] & T['Very hot'], muL_next['Low']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Low'] & T['Very hot'],      muL_next['Low']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Medium'] & T['Very hot'],   muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['High'] & T['Very hot'],     muL_next['Very low']))
rules_props.append(ctrl.Rule(muL['High'] & muL_prev['Very high'] & T['Very hot'],muL_next['Very low']))

# muL_next: muL = Very high, T = Very cold
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very low'] & T['Very cold'], muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Low'] & T['Very cold'],      muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Medium'] & T['Very cold'],   muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['High'] & T['Very cold'],     muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very high'] & T['Very cold'],muL_next['Very high']))

# muL_next: muL = Very high, T = Cold
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very low'] & T['Cold'], muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Low'] & T['Cold'],      muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Medium'] & T['Cold'],   muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['High'] & T['Cold'],     muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very high'] & T['Cold'],muL_next['Very high']))

# muL_next: muL = Very high, T = Warm
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very low'] & T['Warm'], muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Low'] & T['Warm'],      muL_next['Very high']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Medium'] & T['Warm'],   muL_next['High']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['High'] & T['Warm'],     muL_next['High']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very high'] & T['Warm'],muL_next['High']))

# muL_next: muL = Very high, T = Hot
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very low'] & T['Hot'], muL_next['High']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Low'] & T['Hot'],      muL_next['High']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Medium'] & T['Hot'],   muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['High'] & T['Hot'],     muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very high'] & T['Hot'],muL_next['Medium']))

# muL_next: muL = Very high, T = Very hot
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very low'] & T['Very hot'], muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Low'] & T['Very hot'],      muL_next['Medium']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Medium'] & T['Very hot'],   muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['High'] & T['Very hot'],     muL_next['Low']))
rules_props.append(ctrl.Rule(muL['Very high'] & muL_prev['Very high'] & T['Very hot'],muL_next['Low']))


# sigma_next based on sigma, sigma_prev and T

# sigma_next: sigma = Very low, T = Very cold
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very low'] & T['Very cold'], sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Low'] & T['Very cold'],      sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Medium'] & T['Very cold'],   sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['High'] & T['Very cold'],     sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very high'] & T['Very cold'],sigma_next['Low']))

# sigma_next: sigma = Very low, T = Cold
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very low'] & T['Cold'], sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Low'] & T['Cold'],      sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Medium'] & T['Cold'],   sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['High'] & T['Cold'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very high'] & T['Cold'],sigma_next['Very low']))

# sigma_next: sigma = Very low, T = Warm
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very low'] & T['Warm'], sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Low'] & T['Warm'],      sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Medium'] & T['Warm'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['High'] & T['Warm'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very high'] & T['Warm'],sigma_next['Very low']))

# sigma_next: sigma = Very low, T = Hot
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very low'] & T['Hot'], sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Low'] & T['Hot'],      sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Medium'] & T['Hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['High'] & T['Hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very high'] & T['Hot'],sigma_next['Very low']))

# sigma_next: sigma = Very low, T = Very hot
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very low'] & T['Very hot'], sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Low'] & T['Very hot'],      sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Medium'] & T['Very hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['High'] & T['Very hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Very low'] & sigma_prev['Very high'] & T['Very hot'],sigma_next['Very low']))

# sigma_next: sigma = Low, T = Very cold
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very low'] & T['Very cold'], sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Low'] & T['Very cold'],      sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Medium'] & T['Very cold'],   sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['High'] & T['Very cold'],     sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very high'] & T['Very cold'],sigma_next['Medium']))

# sigma_next: sigma = Low, T = Cold
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very low'] & T['Cold'], sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Low'] & T['Cold'],      sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Medium'] & T['Cold'],   sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['High'] & T['Cold'],     sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very high'] & T['Cold'],sigma_next['Low']))

# sigma_next: sigma = Low, T = Warm
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very low'] & T['Warm'], sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Low'] & T['Warm'],      sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Medium'] & T['Warm'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['High'] & T['Warm'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very high'] & T['Warm'],sigma_next['Very low']))

# sigma_next: sigma = Low, T = Hot
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very low'] & T['Hot'], sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Low'] & T['Hot'],      sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Medium'] & T['Hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['High'] & T['Hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very high'] & T['Hot'],sigma_next['Very low']))

# sigma_next: sigma = Low, T = Very hot
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very low'] & T['Very hot'], sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Low'] & T['Very hot'],      sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Medium'] & T['Very hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['High'] & T['Very hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Low'] & sigma_prev['Very high'] & T['Very hot'],sigma_next['Very low']))

# sigma_next: sigma = Medium, T = Very cold
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very low'] & T['Very cold'], sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Low'] & T['Very cold'],      sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Medium'] & T['Very cold'],   sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['High'] & T['Very cold'],     sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very high'] & T['Very cold'],sigma_next['High']))

# sigma_next: sigma = Medium, T = Cold
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very low'] & T['Cold'], sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Low'] & T['Cold'],      sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Medium'] & T['Cold'],   sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['High'] & T['Cold'],     sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very high'] & T['Cold'],sigma_next['Medium']))

# sigma_next: sigma = Medium, T = Warm
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very low'] & T['Warm'], sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Low'] & T['Warm'],      sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Medium'] & T['Warm'],   sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['High'] & T['Warm'],     sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very high'] & T['Warm'],sigma_next['Low']))

# sigma_next: sigma = Medium, T = Hot
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very low'] & T['Hot'], sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Low'] & T['Hot'],      sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Medium'] & T['Hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['High'] & T['Hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very high'] & T['Hot'],sigma_next['Very low']))

# sigma_next: sigma = Medium, T = Very hot
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very low'] & T['Very hot'], sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Low'] & T['Very hot'],      sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Medium'] & T['Very hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['High'] & T['Very hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['Medium'] & sigma_prev['Very high'] & T['Very hot'],sigma_next['Very low']))

# sigma_next: sigma = High, T = Very cold
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very low'] & T['Very cold'], sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Low'] & T['Very cold'],      sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Medium'] & T['Very cold'],   sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['High'] & T['Very cold'],     sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very high'] & T['Very cold'],sigma_next['Very high']))

# sigma_next: sigma = High, T = Cold
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very low'] & T['Cold'], sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Low'] & T['Cold'],      sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Medium'] & T['Cold'],   sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['High'] & T['Cold'],     sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very high'] & T['Cold'],sigma_next['High']))

# sigma_next: sigma = High, T = Warm
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very low'] & T['Warm'], sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Low'] & T['Warm'],      sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Medium'] & T['Warm'],   sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['High'] & T['Warm'],     sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very high'] & T['Warm'],sigma_next['Medium']))

# sigma_next: sigma = High, T = Hot
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very low'] & T['Hot'], sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Low'] & T['Hot'],      sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Medium'] & T['Hot'],   sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['High'] & T['Hot'],     sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very high'] & T['Hot'],sigma_next['Low']))

# sigma_next: sigma = High, T = Very hot
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very low'] & T['Very hot'], sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Low'] & T['Very hot'],      sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Medium'] & T['Very hot'],   sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['High'] & T['Very hot'],     sigma_next['Very low']))
rules_props.append(ctrl.Rule(sigma['High'] & sigma_prev['Very high'] & T['Very hot'],sigma_next['Very low']))

# sigma_next: sigma = Very high, T = Very cold
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very low'] & T['Very cold'], sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Low'] & T['Very cold'],      sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Medium'] & T['Very cold'],   sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['High'] & T['Very cold'],     sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very high'] & T['Very cold'],sigma_next['Very high']))

# sigma_next: sigma = Very high, T = Cold
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very low'] & T['Cold'], sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Low'] & T['Cold'],      sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Medium'] & T['Cold'],   sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['High'] & T['Cold'],     sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very high'] & T['Cold'],sigma_next['Very high']))

# sigma_next: sigma = Very high, T = Warm
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very low'] & T['Warm'], sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Low'] & T['Warm'],      sigma_next['Very high']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Medium'] & T['Warm'],   sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['High'] & T['Warm'],     sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very high'] & T['Warm'],sigma_next['High']))

# sigma_next: sigma = Very high, T = Hot
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very low'] & T['Hot'], sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Low'] & T['Hot'],      sigma_next['High']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Medium'] & T['Hot'],   sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['High'] & T['Hot'],     sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very high'] & T['Hot'],sigma_next['Medium']))

# sigma_next: sigma = Very high, T = Very hot
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very low'] & T['Very hot'], sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Low'] & T['Very hot'],      sigma_next['Medium']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Medium'] & T['Very hot'],   sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['High'] & T['Very hot'],     sigma_next['Low']))
rules_props.append(ctrl.Rule(sigma['Very high'] & sigma_prev['Very high'] & T['Very hot'],sigma_next['Low']))


# muV_next: based on muV, muV_prev and T

# muV_next: muV = Very low, T = Very cold
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very low'] & T['Very cold'], muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Low'] & T['Very cold'],      muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Medium'] & T['Very cold'],   muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['High'] & T['Very cold'],     muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very high'] & T['Very cold'],muV_next['Very low']))

# muV_next: muV = Very low, T = Cold
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very low'] & T['Cold'], muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Low'] & T['Cold'],      muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Medium'] & T['Cold'],   muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['High'] & T['Cold'],     muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very high'] & T['Cold'],muV_next['Very low']))

# muV_next: muV = Very low, T = Warm
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very low'] & T['Warm'], muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Low'] & T['Warm'],      muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Medium'] & T['Warm'],   muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['High'] & T['Warm'],     muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very high'] & T['Warm'],muV_next['Very low']))

# muV_next: muV = Very low, T = Hot
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very low'] & T['Hot'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Low'] & T['Hot'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Medium'] & T['Hot'],   muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['High'] & T['Hot'],     muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very high'] & T['Hot'],muV_next['Low']))

# muV_next: muV = Very low, T = Very hot
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very low'] & T['Very hot'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Low'] & T['Very hot'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Medium'] & T['Very hot'],   muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['High'] & T['Very hot'],     muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Very low'] & muV_prev['Very high'] & T['Very hot'],muV_next['Low']))

# muV_next: muV = Low, T = Very cold
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very low'] & T['Very cold'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Low'] & T['Very cold'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Medium'] & T['Very cold'],   muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['High'] & T['Very cold'],     muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very high'] & T['Very cold'],muV_next['Very low']))

# muV_next: muV = Low, T = Cold
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very low'] & T['Cold'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Low'] & T['Cold'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Medium'] & T['Cold'],   muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['High'] & T['Cold'],     muV_next['Very low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very high'] & T['Cold'],muV_next['Very low']))

# muV_next: muV = Low, T = Warm
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very low'] & T['Warm'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Low'] & T['Warm'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Medium'] & T['Warm'],   muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['High'] & T['Warm'],     muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very high'] & T['Warm'],muV_next['Low']))

# muV_next: muV = Low, T = Hot
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very low'] & T['Hot'], muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Low'] & T['Hot'],      muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Medium'] & T['Hot'],   muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['High'] & T['Hot'],     muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very high'] & T['Hot'],muV_next['Low']))

# muV_next: muV = Low, T = Very hot
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very low'] & T['Very hot'], muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Low'] & T['Very hot'],      muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Medium'] & T['Very hot'],   muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['High'] & T['Very hot'],     muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Low'] & muV_prev['Very high'] & T['Very hot'],muV_next['Low']))

# muV_next: muV = Medium, T = Very cold
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very low'] & T['Very cold'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Low'] & T['Very cold'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Medium'] & T['Very cold'],   muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['High'] & T['Very cold'],     muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very high'] & T['Very cold'],muV_next['Low']))

# muV_next: muV = Medium, T = Cold
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very low'] & T['Cold'], muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Low'] & T['Cold'],      muV_next['Low']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Medium'] & T['Cold'],   muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['High'] & T['Cold'],     muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very high'] & T['Cold'],muV_next['Medium']))

# muV_next: muV = Medium, T = Warm
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very low'] & T['Warm'], muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Low'] & T['Warm'],      muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Medium'] & T['Warm'],   muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['High'] & T['Warm'],     muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very high'] & T['Warm'],muV_next['Medium']))

# muV_next: muV = Medium, T = Hot
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very low'] & T['Hot'], muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Low'] & T['Hot'],      muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Medium'] & T['Hot'],   muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['High'] & T['Hot'],     muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very high'] & T['Hot'],muV_next['Medium']))

# muV_next: muV = Medium, T = Very hot
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very low'] & T['Very hot'], muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Low'] & T['Very hot'],      muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Medium'] & T['Very hot'],   muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['High'] & T['Very hot'],     muV_next['High']))
rules_props.append(ctrl.Rule(muV['Medium'] & muV_prev['Very high'] & T['Very hot'],muV_next['Medium']))

# muV_next: muV = High, T = Very cold
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very low'] & T['Very cold'], muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Low'] & T['Very cold'],      muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Medium'] & T['Very cold'],   muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['High'] & T['Very cold'],     muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very high'] & T['Very cold'],muV_next['Medium']))

# muV_next: muV = High, T = Cold
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very low'] & T['Cold'], muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Low'] & T['Cold'],      muV_next['Medium']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Medium'] & T['Cold'],   muV_next['High']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['High'] & T['Cold'],     muV_next['High']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very high'] & T['Cold'],muV_next['High']))

# muV_next: muV = High, T = Warm
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very low'] & T['Warm'], muV_next['High']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Low'] & T['Warm'],      muV_next['High']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Medium'] & T['Warm'],   muV_next['High']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['High'] & T['Warm'],     muV_next['High']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very high'] & T['Warm'],muV_next['High']))

# muV_next: muV = High, T = Hot
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very low'] & T['Hot'], muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Low'] & T['Hot'],      muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Medium'] & T['Hot'],   muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['High'] & T['Hot'],     muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very high'] & T['Hot'],muV_next['High']))

# muV_next: muV = High, T = Very hot
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very low'] & T['Very hot'], muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Low'] & T['Very hot'],      muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Medium'] & T['Very hot'],   muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['High'] & T['Very hot'],     muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['High'] & muV_prev['Very high'] & T['Very hot'],muV_next['High']))

# muV_next: muV = Very high, T = Very cold
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very low'] & T['Very cold'], muV_next['High']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Low'] & T['Very cold'],      muV_next['High']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Medium'] & T['Very cold'],   muV_next['High']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['High'] & T['Very cold'],     muV_next['High']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very high'] & T['Very cold'],muV_next['High']))

# muV_next: muV = Very high, T = Cold
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very low'] & T['Cold'], muV_next['High']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Low'] & T['Cold'],      muV_next['High']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Medium'] & T['Cold'],   muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['High'] & T['Cold'],     muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very high'] & T['Cold'],muV_next['Very high']))

# muV_next: muV = Very high, T = Warm
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very low'] & T['Warm'], muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Low'] & T['Warm'],      muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Medium'] & T['Warm'],   muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['High'] & T['Warm'],     muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very high'] & T['Warm'],muV_next['Very high']))

# muV_next: muV = Very high, T = Hot
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very low'] & T['Hot'], muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Low'] & T['Hot'],      muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Medium'] & T['Hot'],   muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['High'] & T['Hot'],     muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very high'] & T['Hot'],muV_next['Very high']))

# muV_next: muV = Very high, T = Very hot
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very low'] & T['Very hot'], muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Low'] & T['Very hot'],      muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Medium'] & T['Very hot'],   muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['High'] & T['Very hot'],     muV_next['Very high']))
rules_props.append(ctrl.Rule(muV['Very high'] & muV_prev['Very high'] & T['Very hot'],muV_next['Very high']))




# subsystem 10: Liquid Holdup (h_next)
# Future liquid height based on h, h_prev, L_in, and weep_level.
rules_holdup = []

# h = Very low, h_prev = Very low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very low, L_in = High
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['High'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['High'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['High'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['High'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Medium'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Medium'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Low, L_in = High
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['High'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['High'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['High'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['High'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very high'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very high'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very high'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Medium, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Medium, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Medium, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Medium, L_in = High
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Medium, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Very low, h_prev = High, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = High, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = High, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = High, L_in = High
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = High, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['High'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Very low, h_prev = Very high, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very high, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very high, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very high, L_in = High
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Very low, h_prev = Very high, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Low, h_prev = Very low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very low, L_in = High
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['High'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['High'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['High'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['High'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Low, L_in = High
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))


# h = Low, h_prev = Medium, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Medium, L_in = Low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Medium, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Medium, L_in = High
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Medium, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Low, h_prev = High, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = High, L_in = Low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = High, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = High, L_in = High
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = High, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['High'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Low, h_prev = Very high, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very high, L_in = Low
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very high, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very high, L_in = High
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Low, h_prev = Very high, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Low'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Medium, h_prev = Very low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Medium'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Medium'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very low, L_in = High
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['High'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['High'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['High'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['High'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['High'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very high'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very high'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Low']))

# h = Medium, h_prev = Low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Medium'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Medium'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Medium'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Low, L_in = High
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['High'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['High'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['High'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['High'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['High'] & weep_level['Severe'],   h_next['Low']))

# h = Medium, h_prev = Low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very high'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very high'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Medium']))

# h = Medium, h_prev = Medium, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Medium, L_in = Low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Medium, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Medium'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Medium'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Medium, L_in = High
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['High'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['High'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['High'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['High'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['High'] & weep_level['Severe'],   h_next['Low']))

# h = Medium, h_prev = Medium, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very high'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Severe'],   h_next['Medium']))

# h = Medium, h_prev = High, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = High, L_in = Low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = High, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Medium'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Medium'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Medium'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Medium'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = High, L_in = High
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['High'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['High'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['High'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['High'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['High'] & weep_level['Severe'],   h_next['Low']))

# h = Medium, h_prev = High, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very high'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very high'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['High'] & L_in['Very high'] & weep_level['Severe'],   h_next['Medium']))

# h = Medium, h_prev = Very high, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very high, L_in = Low
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very high, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Medium'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Medium'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = Medium, h_prev = Very high, L_in = High
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['High'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['High'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['High'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['High'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['High'] & weep_level['Severe'],   h_next['Low']))

# h = Medium, h_prev = Very high, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very high'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Medium'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Severe'],   h_next['Medium']))

# h = High, h_prev = Very low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Very low, L_in = Low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Very low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Medium'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Medium'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Very low, L_in = High
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['High'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['High'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['High'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['High'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['High'] & weep_level['Severe'],   h_next['Low']))

# h = High, h_prev = Very low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very high'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Medium']))

# h = High, h_prev = Low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Low, L_in = Low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Medium'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Medium'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Medium'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Low, L_in = High
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['High'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['High'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['High'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['High'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['High'] & weep_level['Severe'],   h_next['Low']))

# h = High, h_prev = Low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very high'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very high'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Low'] & L_in['Very high'] & weep_level['Severe'],   h_next['Medium']))

# h = High, h_prev = Medium, L_in = Very low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very low'] & weep_level['None'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Low'],      h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Medium, L_in = Low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Medium, L_in = Medium
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Medium'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Medium'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Severe'],   h_next['Low']))

# h = High, h_prev = Medium, L_in = High
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['High'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['High'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['High'] & weep_level['Severe'],   h_next['Medium']))

# h = High, h_prev = Medium, L_in = Very high
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Severe'],   h_next['High']))

# h = High, h_prev = High, L_in = Very low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = High, L_in = Low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = High, L_in = Medium
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Medium'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Medium'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Medium'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Medium'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Medium'] & weep_level['Severe'],   h_next['Low']))

# h = High, h_prev = High, L_in = High
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['High'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['High'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['High'] & weep_level['Severe'],   h_next['Medium']))

# h = High, h_prev = High, L_in = Very high
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['High'] & L_in['Very high'] & weep_level['Severe'],   h_next['High']))

# h = High, h_prev = Very high, L_in = Very low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Very high, L_in = Low
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = High, h_prev = Very high, L_in = Medium
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Medium'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Medium'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Severe'],   h_next['Low']))

# h = High, h_prev = Very high, L_in = High
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['High'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['High'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['High'] & weep_level['Severe'],   h_next['Medium']))

# h = High, h_prev = Very high, L_in = Very high
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['High'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Severe'],   h_next['High']))

# h = Very high, h_prev = Very low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Very low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Very low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Medium'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Medium'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Low']))

# h = Very high, h_prev = Very low, L_in = High
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['High'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['High'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['High'] & weep_level['Severe'],   h_next['Medium']))

# h = Very high, h_prev = Very low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very low'] & L_in['Very high'] & weep_level['Severe'],   h_next['High']))

# h = Very high, h_prev = Low, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Low, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Low, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Medium'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Medium'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Medium'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Medium'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Medium'] & weep_level['Severe'],   h_next['Low']))

# h = Very high, h_prev = Low, L_in = High
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['High'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['High'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['High'] & weep_level['Severe'],   h_next['Medium']))

# h = Very high, h_prev = Low, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Low'] & L_in['Very high'] & weep_level['Severe'],   h_next['High']))

# h = Very high, h_prev = Medium, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very low'] & weep_level['None'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Low'],      h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Moderate'], h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very low'] & weep_level['High'],     h_next['Very low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Medium, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Medium, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Medium'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Medium'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Medium'] & weep_level['Severe'],   h_next['Medium']))

# h = Very high, h_prev = Medium, L_in = High
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['High'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['High'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['High'] & weep_level['Severe'],   h_next['High']))

# h = Very high, h_prev = Medium, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Medium'] & L_in['Very high'] & weep_level['Severe'],   h_next['Very high']))

# h = Very high, h_prev = High, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = High, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Low'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Low'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Low'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Low'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Low'] & weep_level['Severe'],   h_next['Low']))

# h = Very high, h_prev = High, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Medium'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Medium'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Medium'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Medium'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Medium'] & weep_level['Severe'],   h_next['Medium']))

# h = Very high, h_prev = High, L_in = High
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['High'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['High'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['High'] & weep_level['Severe'],   h_next['High']))

# h = Very high, h_prev = High, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['High'] & L_in['Very high'] & weep_level['Severe'],   h_next['Very high']))

# h = Very high, h_prev = Very high, L_in = Very low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very low'] & weep_level['None'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Low'],      h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Moderate'], h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very low'] & weep_level['High'],     h_next['Low']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very low'] & weep_level['Severe'],   h_next['Very low']))

# h = Very high, h_prev = Very high, L_in = Low
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Low'] & weep_level['None'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Low'] & weep_level['Low'],      h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Low'] & weep_level['Moderate'], h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Low'] & weep_level['High'],     h_next['Medium']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Low'] & weep_level['Severe'],   h_next['Low']))

# h = Very high, h_prev = Very high, L_in = Medium
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Medium'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Moderate'], h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Medium'] & weep_level['High'],     h_next['High']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Medium'] & weep_level['Severe'],   h_next['Medium']))

# h = Very high, h_prev = Very high, L_in = High
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['High'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['High'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['High'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['High'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['High'] & weep_level['Severe'],   h_next['High']))

# h = Very high, h_prev = Very high, L_in = Very high
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very high'] & weep_level['None'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Low'],      h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Moderate'], h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very high'] & weep_level['High'],     h_next['Very high']))
rules_holdup.append(ctrl.Rule(h['Very high'] & h_prev['Very high'] & L_in['Very high'] & weep_level['Severe'],   h_next['Very high']))




# Subsystem 11: Pressure Dynamics (P_below_next, P_above_next)
# Future pressures based on h, current pressure, and previous pressure.

rules_pressure = []

# P_below_next: h = Very low, P_below = Very low
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very low'] & P_below_prev['Very low'], P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very low'] & P_below_prev['Low'],      P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Very low, P_below = Low
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Low'] & P_below_prev['Very low'], P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Low'] & P_below_prev['Low'],      P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Very low, P_below = Medium
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Medium'] & P_below_prev['Very low'], P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Medium'] & P_below_prev['Low'],      P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Medium'] & P_below_prev['Medium'],   P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Medium'] & P_below_prev['High'],     P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Medium'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Very low, P_below = High
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['High'] & P_below_prev['Very low'], P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['High'] & P_below_prev['Low'],      P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['High'] & P_below_prev['Medium'],   P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['High'] & P_below_prev['High'],     P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['High'] & P_below_prev['Very high'],P_below_next['Low']))

# P_below_next: h = Very low, P_below = Very high
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very high'] & P_below_prev['Very low'], P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very high'] & P_below_prev['Low'],      P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very high'] & P_below_prev['Medium'],   P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very high'] & P_below_prev['High'],     P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_below['Very high'] & P_below_prev['Very high'],P_below_next['Medium']))

# P_below_next: h = Low, P_below = Very low
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very low'] & P_below_prev['Very low'], P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very low'] & P_below_prev['Low'],      P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Low, P_below = Low
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Low'] & P_below_prev['Very low'], P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Low'] & P_below_prev['Low'],      P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Low, P_below = Medium
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Medium'] & P_below_prev['Very low'], P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Medium'] & P_below_prev['Low'],      P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Medium'] & P_below_prev['Medium'],   P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Medium'] & P_below_prev['High'],     P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Medium'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Low, P_below = High
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['High'] & P_below_prev['Very low'], P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['High'] & P_below_prev['Low'],      P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['High'] & P_below_prev['Medium'],   P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['High'] & P_below_prev['High'],     P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['High'] & P_below_prev['Very high'],P_below_next['Medium']))

# P_below_next: h = Low, P_below = Very high
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very high'] & P_below_prev['Very low'], P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very high'] & P_below_prev['Low'],      P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very high'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very high'] & P_below_prev['High'],     P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_below['Very high'] & P_below_prev['Very high'],P_below_next['High']))

# P_below_next: h = Medium, P_below = Very low
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very low'] & P_below_prev['Very low'], P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very low'] & P_below_prev['Low'],      P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Medium, P_below = Low
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Low'] & P_below_prev['Very low'], P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Low'] & P_below_prev['Low'],      P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Medium, P_below = Medium
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Medium'] & P_below_prev['Very low'], P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Medium'] & P_below_prev['Low'],      P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Medium'] & P_below_prev['Medium'],   P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Medium'] & P_below_prev['High'],     P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Medium'] & P_below_prev['Very high'],P_below_next['Low']))

# P_below_next: h = Medium, P_below = High
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['High'] & P_below_prev['Very low'], P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['High'] & P_below_prev['Low'],      P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['High'] & P_below_prev['Medium'],   P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['High'] & P_below_prev['High'],     P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['High'] & P_below_prev['Very high'],P_below_next['Medium']))

# P_below_next: h = Medium, P_below = Very high
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very high'] & P_below_prev['Very low'], P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very high'] & P_below_prev['Low'],      P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very high'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very high'] & P_below_prev['High'],     P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_below['Very high'] & P_below_prev['Very high'],P_below_next['Very high']))

# P_below_next: h = High, P_below = Very low
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very low'] & P_below_prev['Very low'], P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very low'] & P_below_prev['Low'],      P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very low'] & P_below_prev['Medium'],   P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = High, P_below = Low
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Low'] & P_below_prev['Very low'], P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Low'] & P_below_prev['Low'],      P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Low'] & P_below_prev['Medium'],   P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = High, P_below = Medium
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Medium'] & P_below_prev['Very low'], P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Medium'] & P_below_prev['Low'],      P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Medium'] & P_below_prev['Medium'],   P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Medium'] & P_below_prev['High'],     P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Medium'] & P_below_prev['Very high'],P_below_next['Low']))

# P_below_next: h = High, P_below = High
rules_pressure.append(ctrl.Rule(h['High'] & P_below['High'] & P_below_prev['Very low'], P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['High'] & P_below_prev['Low'],      P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['High'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['High'] & P_below_prev['High'],     P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['High'] & P_below_prev['Very high'],P_below_next['High']))

# P_below_next: h = High, P_below = Very high
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very high'] & P_below_prev['Very low'], P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very high'] & P_below_prev['Low'],      P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very high'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very high'] & P_below_prev['High'],     P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_below['Very high'] & P_below_prev['Very high'],P_below_next['Very high']))

# P_below_next: h = Very high, P_below = Very low
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very low'] & P_below_prev['Very low'], P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very low'] & P_below_prev['Low'],      P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very low'] & P_below_prev['Medium'],   P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very low'] & P_below_prev['High'],     P_below_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Very high, P_below = Low
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Low'] & P_below_prev['Very low'], P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Low'] & P_below_prev['Low'],      P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Low'] & P_below_prev['Medium'],   P_below_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Low'] & P_below_prev['High'],     P_below_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Low'] & P_below_prev['Very high'],P_below_next['Very low']))

# P_below_next: h = Very high, P_below = Medium
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Medium'] & P_below_prev['Very low'], P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Medium'] & P_below_prev['Low'],      P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Medium'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Medium'] & P_below_prev['High'],     P_below_next['High']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Medium'] & P_below_prev['Very high'],P_below_next['Medium']))

# P_below_next: h = Very high, P_below = High
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['High'] & P_below_prev['Very low'], P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['High'] & P_below_prev['Low'],      P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['High'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['High'] & P_below_prev['High'],     P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['High'] & P_below_prev['Very high'],P_below_next['Very high']))

# P_below_next: h = Very high, P_below = Very high
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very high'] & P_below_prev['Very low'], P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very high'] & P_below_prev['Low'],      P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very high'] & P_below_prev['Medium'],   P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very high'] & P_below_prev['High'],     P_below_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_below['Very high'] & P_below_prev['Very high'],P_below_next['Very high']))

# P_above_next: h = Very low, P_above = Very low
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very low'] & P_above_prev['Very low'], P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very low'] & P_above_prev['Low'],      P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very low'] & P_above_prev['Medium'],   P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very low'] & P_above_prev['High'],     P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very low'] & P_above_prev['Very high'],P_above_next['High']))

# P_above_next: h = Very low, P_above = Low
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Low'] & P_above_prev['Very low'], P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Low'] & P_above_prev['Low'],      P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Low'] & P_above_prev['Medium'],   P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Low'] & P_above_prev['High'],     P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Low'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Very low, P_above = Medium
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Medium'] & P_above_prev['Very low'], P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Medium'] & P_above_prev['Low'],      P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Medium'] & P_above_prev['Medium'],   P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Medium'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Medium'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Very low, P_above = High
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['High'] & P_above_prev['Very low'], P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['High'] & P_above_prev['Low'],      P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['High'] & P_above_prev['Medium'],   P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['High'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['High'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Very low, P_above = Very high
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very high'] & P_above_prev['Very low'], P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very high'] & P_above_prev['Low'],      P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very high'] & P_above_prev['Medium'],   P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very high'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Very low'] & P_above['Very high'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Low, P_above = Very low
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very low'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very low'] & P_above_prev['Low'],      P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very low'] & P_above_prev['Medium'],   P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very low'] & P_above_prev['High'],     P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very low'] & P_above_prev['Very high'],P_above_next['Medium']))

# P_above_next: h = Low, P_above = Low
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Low'] & P_above_prev['Very low'], P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Low'] & P_above_prev['Low'],      P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Low'] & P_above_prev['Medium'],   P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Low'] & P_above_prev['High'],     P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Low'] & P_above_prev['Very high'],P_above_next['High']))

# P_above_next: h = Low, P_above = Medium
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Medium'] & P_above_prev['Very low'], P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Medium'] & P_above_prev['Low'],      P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Medium'] & P_above_prev['Medium'],   P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Medium'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Medium'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Low, P_above = High
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['High'] & P_above_prev['Very low'], P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['High'] & P_above_prev['Low'],      P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['High'] & P_above_prev['Medium'],   P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['High'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['High'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Low, P_above = Very high
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very high'] & P_above_prev['Very low'], P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very high'] & P_above_prev['Low'],      P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very high'] & P_above_prev['Medium'],   P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very high'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Low'] & P_above['Very high'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = Medium, P_above = Very low
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very low'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very low'] & P_above_prev['Low'],      P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very low'] & P_above_prev['Medium'],   P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very low'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very low'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = Medium, P_above = Low
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Low'] & P_above_prev['Very low'], P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Low'] & P_above_prev['Low'],      P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Low'] & P_above_prev['Medium'],   P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Low'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Low'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = Medium, P_above = Medium
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Medium'] & P_above_prev['Very low'], P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Medium'] & P_above_prev['Low'],      P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Medium'] & P_above_prev['Medium'],   P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Medium'] & P_above_prev['High'],     P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Medium'] & P_above_prev['Very high'],P_above_next['Low']))

# P_above_next: h = Medium, P_above = High
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['High'] & P_above_prev['Very low'], P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['High'] & P_above_prev['Low'],      P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['High'] & P_above_prev['Medium'],   P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['High'] & P_above_prev['High'],     P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['High'] & P_above_prev['Very high'],P_above_next['Medium']))

# P_above_next: h = Medium, P_above = Very high
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very high'] & P_above_prev['Very low'], P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very high'] & P_above_prev['Low'],      P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very high'] & P_above_prev['Medium'],   P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very high'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['Medium'] & P_above['Very high'] & P_above_prev['Very high'],P_above_next['Very high']))

# P_above_next: h = High, P_above = Very low
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very low'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very low'] & P_above_prev['Low'],      P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very low'] & P_above_prev['Medium'],   P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very low'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very low'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = High, P_above = Low
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Low'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Low'] & P_above_prev['Low'],      P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Low'] & P_above_prev['Medium'],   P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Low'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Low'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = High, P_above = Medium
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Medium'] & P_above_prev['Very low'], P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Medium'] & P_above_prev['Low'],      P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Medium'] & P_above_prev['Medium'],   P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Medium'] & P_above_prev['High'],     P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Medium'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = High, P_above = High
rules_pressure.append(ctrl.Rule(h['High'] & P_above['High'] & P_above_prev['Very low'], P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['High'] & P_above_prev['Low'],      P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['High'] & P_above_prev['Medium'],   P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['High'] & P_above_prev['High'],     P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['High'] & P_above_prev['Very high'],P_above_next['Medium']))

# P_above_next: h = High, P_above = Very high
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very high'] & P_above_prev['Very low'], P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very high'] & P_above_prev['Low'],      P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very high'] & P_above_prev['Medium'],   P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very high'] & P_above_prev['High'],     P_above_next['Very high']))
rules_pressure.append(ctrl.Rule(h['High'] & P_above['Very high'] & P_above_prev['Very high'],P_above_next['High']))

# P_above_next: h = Very high, P_above = Very low
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very low'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very low'] & P_above_prev['Low'],      P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very low'] & P_above_prev['Medium'],   P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very low'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very low'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = Very high, P_above = Low
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Low'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Low'] & P_above_prev['Low'],      P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Low'] & P_above_prev['Medium'],   P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Low'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Low'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = Very high, P_above = Medium
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Medium'] & P_above_prev['Very low'], P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Medium'] & P_above_prev['Low'],      P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Medium'] & P_above_prev['Medium'],   P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Medium'] & P_above_prev['High'],     P_above_next['Very low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Medium'] & P_above_prev['Very high'],P_above_next['Very low']))

# P_above_next: h = Very high, P_above = High
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['High'] & P_above_prev['Very low'], P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['High'] & P_above_prev['Low'],      P_above_next['Low']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['High'] & P_above_prev['Medium'],   P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['High'] & P_above_prev['High'],     P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['High'] & P_above_prev['Very high'],P_above_next['Low']))

# P_above_next: h = Very high, P_above = Very high
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very high'] & P_above_prev['Very low'], P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very high'] & P_above_prev['Low'],      P_above_next['Medium']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very high'] & P_above_prev['Medium'],   P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very high'] & P_above_prev['High'],     P_above_next['High']))
rules_pressure.append(ctrl.Rule(h['Very high'] & P_above['Very high'] & P_above_prev['Very high'],P_above_next['Medium']))







# Build Fuzzy Control systems and Simulators
# Each rule set is compiled into a control system and a simulation object.

sys_dp_tot = ctrl.ControlSystem(rules_dp_tot)
sim_dp_tot = ctrl.ControlSystemSimulation(sys_dp_tot)

sys_aero = ctrl.ControlSystem(rules_aero)
sim_aero = ctrl.ControlSystemSimulation(sys_aero)

sys_weep_entr = ctrl.ControlSystem(rules_weep_entr)
sim_weep_entr = ctrl.ControlSystemSimulation(sys_weep_entr)

sys_dcb = ctrl.ControlSystem(rules_dcb)
sim_dcb = ctrl.ControlSystemSimulation(sys_dcb)

sys_flood = ctrl.ControlSystem(rules_flood)
sim_flood = ctrl.ControlSystemSimulation(sys_flood)

sys_froth = ctrl.ControlSystem(rules_froth)
sim_froth = ctrl.ControlSystemSimulation(sys_froth)

sys_liquid = ctrl.ControlSystem(rules_liq_inflow)
sim_liquid = ctrl.ControlSystemSimulation(sys_liquid)

sys_thermal = ctrl.ControlSystem(rules_thermal)
sim_thermal = ctrl.ControlSystemSimulation(sys_thermal)

sys_props = ctrl.ControlSystem(rules_props)
sim_props = ctrl.ControlSystemSimulation(sys_props)

sys_holdup = ctrl.ControlSystem(rules_holdup)
sim_holdup = ctrl.ControlSystemSimulation(sys_holdup)

sys_pressure = ctrl.ControlSystem(rules_pressure)
sim_pressure = ctrl.ControlSystemSimulation(sys_pressure)


# Simulation Cofiguration
N_steps = 100      # Number of time steps
dt = 1             # Time step size

# Initialize to store all output variables
results = {
    'time': [],
    'h': [], 'dp_dry': [], 'dp_wet': [], 'T': [],
    'rhoV': [], 'muL': [], 'sigma': [], 'muV': [],
    'reflux': [], 'L_in': [],
    'uV': [], 'ReV': [],
    'weep': [], 'entr': [], 'flood': [], 'dcb': [],
    'aer': [], 'eff': [], 'stab': [], 'foam': [], 'ripple': [],
    'L_out': [], 'weep_level': [], 'flood_level': [], 'entr_level': []
}

print("Starting dynamic simulation...")


# Simulation Fucn.
def simulate_tray(pos_val, params, N_steps, dt=1):

    # Extract parameters into local variables
    k_s_val = params['k_s']
    h_val = params['h']
    T_val = params['T']
    rhoV_val = params['rhoV']
    muL_val = params['muL']
    sigma_val = params['sigma']
    muV_val = params['muV']
    reflux_val = params['reflux']
    L_in_val = params['L_in']
    P_below_val = params['P_below']
    P_above_val = params['P_above']
    P_below_prev_val = params.get('P_below_prev', P_below_val)
    P_above_prev_val = params.get('P_above_prev', P_above_val)

    h_prev_val = params.get('h_prev', h_val)
    T_prev_val = params.get('T_prev', T_val)
    rhoV_prev_val = params.get('rhoV_prev', rhoV_val)
    muL_prev_val = params.get('muL_prev', muL_val)
    sigma_prev_val = params.get('sigma_prev', sigma_val)
    muV_prev_val = params.get('muV_prev', muV_val)
    reflux_prev_val = params.get('reflux_prev', reflux_val)
    L_in_prev_val = params.get('L_in_prev', L_in_val)

    MW = params['MW']
    aer_in = params['aer_in']
    tray_location = params['tray_location']
    theta = params['theta']
    d_h = params['d_h']
    pitch = params['pitch']
    shape = params['shape']
    pattern = params['pattern']
    T_spacing = params['T_spacing']
    A_dc = params['A_dc']
    h_w = params['h_w']

    # Local results storage for this simulation
    results = {
        'time': [], 'h': [], 'T': [], 'rhoV': [], 'muL': [], 'sigma': [], 'muV': [],
        'reflux': [], 'L_in': [],
        'P_below': [], 'P_above': [],
        'uV': [], 'ReV': [],
        'weep': [], 'entr': [], 'flood': [], 'dcb': [],
        'aer': [], 'eff': [], 'stab': [], 'foam': [], 'ripple': [],
        'L_out': [], 'weep_level': [], 'flood_level': [], 'entr_level': []
    }
    tray_location_val = params['tray_location']
    
    # Time delay for reflux due to tray location
    delay_steps = int(tray_location_val * 30)
    reflux_history = deque(maxlen=delay_steps + 1)
    
    for _ in range(delay_steps + 1):
        reflux_history.append(reflux_val)

    # Main simulation loop
    for t in range(N_steps):
    

        # Compute total pressure drop
        sim_dp_tot.input['P_below'] = P_below_val
        sim_dp_tot.input['P_above'] = P_above_val
        sim_dp_tot.compute()
        dp_tot_val = sim_dp_tot.output['dp_tot_crisp']

        # Compute vapor velocity and Reynolds number
        sim_aero.input['dp_tot'] = dp_tot_val
        sim_aero.input['rhoV'] = rhoV_val
        sim_aero.input['muV'] = muV_val
        sim_aero.input['k_s'] = k_s_val
        sim_aero.compute()
        uV = sim_aero.output['uV']
        ReV = sim_aero.output['ReV']

        # Compute weeping and entrainment
        sim_weep_entr.input['h'] = h_val
        sim_weep_entr.input['dp_tot'] = dp_tot_val
        sim_weep_entr.input['uV_in'] = uV
        sim_weep_entr.input['rhoV'] = rhoV_val
        sim_weep_entr.input['T_spacing'] = T_spacing
        sim_weep_entr.compute()
        weep = sim_weep_entr.output['weep']
        entr = sim_weep_entr.output['entr']
        weep_level = weep

        # Compute downcomer backup
        sim_dcb.input['h'] = h_val
        sim_dcb.input['A_dc'] = A_dc
        sim_dcb.input['dp_tot'] = dp_tot_val
        sim_dcb.compute()
        dcb = sim_dcb.output['dcb']

        # Compute flooding
        sim_flood.input['dcb_in'] = dcb
        sim_flood.input['dp_tot'] = dp_tot_val
        sim_flood.compute()
        flood = sim_flood.output['flood']
        flood_level = flood
        entr_level = entr

        # Compute froth performance
        sim_froth.input['h'] = h_val
        sim_froth.input['dp_tot'] = dp_tot_val
        sim_froth.input['sigma'] = sigma_val
        sim_froth.input['muL'] = muL_val
        sim_froth.input['pos'] = pos_val
        sim_froth.input['theta'] = theta
        sim_froth.input['aer_in'] = aer_in
        sim_froth.input['weep_level'] = weep_level
        sim_froth.input['flood_level'] = flood_level
        sim_froth.compute()
        aer = sim_froth.output['aer']
        eff = sim_froth.output['eff']
        stab = sim_froth.output['stab']
        foam = sim_froth.output['foam']
        ripple = sim_froth.output['ripple']

        # Apply reflux delay
        reflux_effective = reflux_history[0]
        if delay_steps > 0:
            reflux_prev_effective = reflux_history[1] if len(reflux_history) > 1 else reflux_prev_val
        else:
            reflux_prev_effective = reflux_prev_val

        # Compute liquid flows (L_out, reflux_next, L_in_next)
        sim_liquid.input['h'] = h_val
        sim_liquid.input['h_w'] = h_w
        sim_liquid.input['reflux'] = reflux_effective
        sim_liquid.input['T_prev'] = T_prev_val
        sim_liquid.input['reflux_prev'] = reflux_prev_effective
        sim_liquid.input['L_in'] = L_in_val
        sim_liquid.input['tray_location'] = tray_location_val
        sim_liquid.compute()
        L_out = sim_liquid.output['L_out']
        reflux_next = sim_liquid.output['reflux_next']
        L_in_next = sim_liquid.output['L_in_next']
        reflux_history.append(reflux_next)

        # Compute future temperature 
        sim_thermal.input['T'] = T_val
        sim_thermal.input['T_prev'] = T_prev_val
        sim_thermal.input['uV_in'] = uV
        sim_thermal.compute()
        T_next = sim_thermal.output['T_next']

        # Compute future physical properties
        sim_props.input['rhoV'] = rhoV_val
        sim_props.input['rhoV_prev'] = rhoV_prev_val
        sim_props.input['T'] = T_val
        sim_props.input['muL'] = muL_val
        sim_props.input['muL_prev'] = muL_prev_val
        sim_props.input['sigma'] = sigma_val
        sim_props.input['sigma_prev'] = sigma_prev_val
        sim_props.input['muV'] = muV_val
        sim_props.input['muV_prev'] = muV_prev_val
        sim_props.compute()
        rhoV_next = sim_props.output['rhoV_next']
        muL_next = sim_props.output['muL_next']
        sigma_next = sim_props.output['sigma_next']
        muV_next = sim_props.output['muV_next']

        # Compute future liquid height
        sim_holdup.input['h'] = h_val
        sim_holdup.input['h_prev'] = h_prev_val
        sim_holdup.input['L_in'] = L_in_val
        sim_holdup.input['weep_level'] = weep
        sim_holdup.compute()
        h_next = sim_holdup.output['h_next']

        # Compute future pressures
        sim_pressure.input['h'] = h_val
        sim_pressure.input['P_below'] = P_below_val
        sim_pressure.input['P_below_prev'] = P_below_prev_val
        sim_pressure.input['P_above'] = P_above_val
        sim_pressure.input['P_above_prev'] = P_above_prev_val
        sim_pressure.compute()
        P_below_next_val = sim_pressure.output['P_below_next']
        P_above_next_val = sim_pressure.output['P_above_next']

        # Update all state variables for the next time step
        h_prev_val, h_val = h_val, h_next
        T_prev_val, T_val = T_val, T_next
        rhoV_prev_val, rhoV_val = rhoV_val, rhoV_next
        muL_prev_val, muL_val = muL_val, muL_next
        sigma_prev_val, sigma_val = sigma_val, sigma_next
        muV_prev_val, muV_val = muV_val, muV_next
        reflux_prev_val, reflux_val = reflux_val, reflux_next
        L_in_prev_val, L_in_val = L_in_val, L_in_next
        P_below_prev_val, P_below_val = P_below_val, P_below_next_val
        P_above_prev_val, P_above_val = P_above_val, P_above_next_val

        # Record results for this time step
        results['time'].append(t * dt)
        results['h'].append(h_val)
        results['T'].append(T_val)
        results['rhoV'].append(rhoV_val)
        results['muL'].append(muL_val)
        results['sigma'].append(sigma_val)
        results['muV'].append(muV_val)
        results['reflux'].append(reflux_val)
        results['L_in'].append(L_in_val)
        results['P_below'].append(P_below_val)
        results['P_above'].append(P_above_val)
        results['uV'].append(uV)
        results['ReV'].append(ReV)
        results['weep'].append(weep)
        results['entr'].append(entr)
        results['flood'].append(flood)
        results['dcb'].append(dcb)
        results['aer'].append(aer)
        results['eff'].append(eff)
        results['stab'].append(stab)
        results['foam'].append(foam)
        results['ripple'].append(ripple)
        results['L_out'].append(L_out)
        results['weep_level'].append(weep)
        results['flood_level'].append(flood)
        results['entr_level'].append(entr)

    return results

# Initial conditions and fixed design values

baseline_params = {
    'h': 0.10,
    'T': 350,
    'rhoV': 2.0,
    'muL': 0.005,
    'sigma': 0.04,
    'muV': 0.000025,
    'reflux': 0.02,
    'L_in': 0.01,
    'P_below': 105,
    'P_above': 100.0,
    'h_prev': 0.10,
    'T_prev': 350,
    'rhoV_prev': 2.0,
    'muL_prev': 0.005,
    'sigma_prev': 0.04,
    'muV_prev': 0.000025,
    'reflux_prev': 0.02,
    'L_in_prev': 0.01,
    'P_below_prev': 105,
    'P_above_prev': 100.0,
    'MW': 100,
    'aer_in': 0.5,
    'tray_location': 0,
    'theta': 5,
    'd_h': 0.05,
    'pitch': 0.17,
    'shape': 2.0,
    'pattern': 0.5,
    'T_spacing': 0.9,
    'A_dc': 0.15,
    'h_w': 0.10,
    'k_s': 2000
}


# Run Simulation for 3 slope categories and aggregate
aggregated = None

print("Running simulation for Upslope, Center, and Downslope...")
for cat, pos_val in SLOPE_CATEGORIES.items():
    print(f"  {cat}...")
    res = simulate_tray(pos_val, baseline_params, N_steps=N_steps,dt = dt)

    if aggregated is None:
        aggregated = {key: np.zeros(N_steps) for key in res if key != 'time'}

    w = WEIGHTS[cat]
    for key in aggregated:
        aggregated[key] += w * np.array(res[key])

aggregated['time'] = np.arange(N_steps) * dt
df_agg = pd.DataFrame(aggregated)
print("\nAggregation complete. Aggregated tray results stored in 'df_agg'.")

# Plot Results RESULTS

# Apply a clean plot style
plt.style.use('seaborn-v0_8-whitegrid')

# List of variables to plot
plot_vars = [
    'h', 'T', 'rhoV', 'muL', 'sigma', 'muV',
    'reflux', 'L_in', 'P_below', 'P_above',
    'uV', 'ReV',
    'weep', 'entr', 'flood', 'dcb',
    'aer', 'eff', 'stab', 'foam', 'ripple',
    'L_out', 'weep_level', 'flood_level', 'entr_level'
]

plot_vars = [var for var in plot_vars if var in df_agg.columns]

for var in plot_vars:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df_agg['time'], df_agg[var], linewidth=2, color='navy')
    ax.set_title(f'Aggregated {var} vs Time', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (arbitrary units)', fontsize=14)
    ax.set_ylabel(var, fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.7)
    y_min, y_max = df_agg[var].min(), df_agg[var].max()
    y_pad = (y_max - y_min) * 0.05
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    plt.tight_layout()
    plt.show()