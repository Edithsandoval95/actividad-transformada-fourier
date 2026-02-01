# ================================================
# Actividad formativa 2: Transformada de Fourier
# Simulación y análisis de señales en tiempo y frecuencia
# Autora: Bianca Edith Sandoval Palomares (plantilla)
# Librerías: NumPy, Matplotlib (sin SciPy)
# ================================================

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parámetros globales de muestreo
# -----------------------------
fs = 5000               # Frecuencia de muestreo [Hz]
T = 1.0                 # Duración total [s]
N = int(fs * T)         # Número de muestras
t = np.arange(N) / fs   # Vector de tiempo [0, T)
t = t - T/2             # Centrado en 0 para análisis más simétrico

# -----------------------------
# Utilidades de FFT y gráficas
# -----------------------------

def compute_fft(x, fs):
    """
    Calcula la FFT, el eje de frecuencias y hace fftshift para centrar en 0 Hz.
    Normaliza por N para que la magnitud sea interpretable en amplitud.
    """
    N = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, d=1/fs)
    X = np.fft.fftshift(X) / N
    f = np.fft.fftshift(f)
    return f, X

def plot_time_and_spectrum(t, x, fs, titulo="Señal"):
    """
    Grafica la señal en el tiempo y su espectro (magnitud y fase).
    La fase se enmascara donde la magnitud es muy pequeña para evitar ruido visual.
    """
    f, X = compute_fft(x, fs)
    mag = np.abs(X)
    phase = np.angle(X)
    phase = np.unwrap(phase)

    # Máscara para ocultar fase cuando la magnitud ~ 0
    thr = 1e-6 * np.max(mag) if np.max(mag) > 0 else 1e-12
    phase_masked = np.where(mag > thr, phase, np.nan)

    fig, axs = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)

    # Dominio del tiempo
    axs[0].plot(t, x, color='tab:blue')
    axs[0].set_title(f"{titulo} — dominio del tiempo")
    axs[0].set_xlabel("Tiempo [s]")
    axs[0].set_ylabel("Amplitud")
    axs[0].grid(True, alpha=0.3)

    # Magnitud del espectro
    axs[1].plot(f, mag, color='tab:orange')
    axs[1].set_title(f"{titulo} — magnitud del espectro |X(f)|")
    axs[1].set_xlabel("Frecuencia [Hz]")
    axs[1].set_ylabel("Magnitud (normalizada)")
    axs[1].grid(True, alpha=0.3)

    # Fase del espectro
    axs[2].plot(f, phase_masked, color='tab:green')
    axs[2].set_title(f"{titulo} — fase del espectro ∠X(f)")
    axs[2].set_xlabel("Frecuencia [Hz]")
    axs[2].set_ylabel("Fase [rad]")
    axs[2].grid(True, alpha=0.3)

    plt.show()

# -----------------------------
# Señales elementales
# -----------------------------

def rectangular_pulse(t, width=0.1, amplitude=1.0):
    """
    Pulso rectangular centrado en 0 de ancho 'width' segundos y amplitud 'amplitude'.
    rect(t) = amplitude si |t| <= width/2, 0 en otro caso.
    """
    return amplitude * ((np.abs(t) <= (width/2)).astype(float))

def unit_step(t, t0=0.0, value_at_zero=0.5):
    """
    Función escalón u(t - t0). Usamos np.heaviside para incluir valor en t = t0.
    Nota: está truncada por la ventana de observación [−T/2, T/2).
    """
    return np.heaviside(t - t0, value_at_zero)

def sinusoid(t, f0=50, A=1.0, phi=0.0):
    """
    Señal senoidal: A * sin(2π f0 t + phi)
    """
    return A * np.sin(2*np.pi*f0*t + phi)

# -----------------------------
# 1) Generación y visualización de señales
# -----------------------------
x_rect = rectangular_pulse(t, width=0.1, amplitude=1.0)
x_step = unit_step(t, t0=0.0, value_at_zero=0.5)  # escalón que inicia en 0
x_sin  = sinusoid(t, f0=50, A=1.0, phi=0.0)

plot_time_and_spectrum(t, x_rect, fs, "Pulso rectangular (ancho = 0.1 s)")
plot_time_and_spectrum(t, x_step, fs, "Función escalón u(t)")
plot_time_and_spectrum(t, x_sin,  fs, "Senoidal 50 Hz")

# -----------------------------
# 2) Verificación de propiedades de la Transformada de Fourier
# -----------------------------

# --- Propiedad de linealidad: F{a x1 + b x2} = a X1 + b X2 ---
a, b = 0.6, -1.2
x1 = x_rect
x2 = x_sin
x_lin = a*x1 + b*x2

f, X_lin = compute_fft(x_lin, fs)
_, X1 = compute_fft(x1, fs)
_, X2 = compute_fft(x2, fs)

lhs = X_lin
rhs = a*X1 + b*X2
lin_err = np.max(np.abs(lhs - rhs))

print(f"[Linealidad] Error máximo |F{{a x1 + b x2}} - (a X1 + b X2)| = {lin_err:.3e}")

plot_time_and_spectrum(t, x_lin, fs, f"Combinación lineal: {a}·pulso + {b}·seno 50 Hz")

# --- Propiedad de desplazamiento en el tiempo: 
#     Si y(t) = x(t - t0) => Y(f) = X(f)·e^{-j 2π f t0} ---
t0 = 0.003  # 3 ms
n0 = int(np.round(t0 * fs))  # desplazamiento en muestras (entero)
x_shifted = np.roll(x_rect, n0)  # desplazamiento circular (modelo DFT)

f, X = compute_fft(x_rect, fs)
_, Y = compute_fft(x_shifted, fs)

phase_factor = np.exp(-1j * 2*np.pi * f * t0)
Y_pred = X * phase_factor
shift_err = np.max(np.abs(Y - Y_pred))

print(f"[Desplazamiento en el tiempo] Error máximo (desplazamiento {t0*1e3:.1f} ms) = {shift_err:.3e}")

plot_time_and_spectrum(t, x_shifted, fs, f"Pulso rectangular desplazado {t0*1e3:.1f} ms")

# --- Propiedad de escalamiento en el tiempo (equivale a escalamiento en frecuencia):
#     Si y(t) = x(a t) => Y(f) = (1/|a|) X(f / a)
#     Lo aproximamos con interpolación (sin SciPy). ---
def time_scale_signal(t, x, a):
    """
    Calcula y(t) = x(a t) por interpolación lineal.
    Fuera del soporte original, asumimos cero.
    """
    # Creamos función x(t) por interpolación sobre la malla original t
    # Para evaluar en t' = a t
    t_prime = a * t
    # Interpolamos x(t') usando np.interp; fuera de rango -> 0
    y = np.interp(t_prime, t, x, left=0.0, right=0.0)
    return y

a_scale = 2.0  # comprime en el tiempo (más angosto), espectro se "ensancha"
y_scaled = time_scale_signal(t, x_rect, a_scale)

# FFT de y(t) y comparación con (1/|a|) X(f/a)
fX, X_rect = compute_fft(x_rect, fs)
fY, Y_scaled = compute_fft(y_scaled, fs)

# Para comparar, construimos (1/|a|) X(f/a) por interpolación en frecuencia
# X(f/a) se evalúa tomando X_rect en f/a
from numpy import interp
X_theoretical = (1/np.abs(a_scale)) * interp(fY / a_scale, fX, X_rect.real, left=0, right=0) \
                                  + 1j * (1/np.abs(a_scale)) * interp(fY / a_scale, fX, X_rect.imag, left=0, right=0)
scale_err = np.max(np.abs(Y_scaled - X_theoretical))

print(f"[Escalamiento en el tiempo ↔ escalamiento en frecuencia] Error máximo (a={a_scale}) = {scale_err:.3e}")

plot_time_and_spectrum(t, y_scaled, fs, f"Pulso escalado en tiempo: x({a_scale}·t)")

# --- Propiedad de modulación (desplazamiento en frecuencia):
#     Si y(t) = x(t)·cos(2π f_c t) => Y(f) = 0.5[X(f-f_c)+X(f+f_c)]
f_c = 200.0
y_mod = x_rect * np.cos(2*np.pi*f_c*t)
plot_time_and_spectrum(t, y_mod, fs, f"Modulación: pulso × cos(2π·{f_c}·t)")

print("\nNOTAS:")
print("- Los errores pequeños son esperables por muestreo, truncamiento y uso de interpolación.")
print("- En señales discontinuas (escalón, pulso), observarás oscilaciones (fenómeno de Gibbs) en el espectro.")
print("- La FFT asume periodicidad; el desplazamiento por np.roll es circular, consistente con la DFT.")