# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 12:20:17 2025

@author: Lucia
"""
import numpy as np
from scipy.fftpack import fftn, ifftn, fftshift, ifftshift
from scipy.linalg import circulant, pinv
import matplotlib.pyplot as plt

def create_centered_kernel(image_shape, radius=10):
    """Crea un kernel PSF perfectamente centrado"""
    kernel = np.zeros(image_shape)
    center = np.array(image_shape) // 2
    
    y, x = np.ogrid[-center[0]:image_shape[0]-center[0], 
                    -center[1]:image_shape[1]-center[1]]
    
    distance = np.sqrt(x**2 + y**2)
    kernel = np.sqrt(np.maximum(radius**2 - distance**2, 0))
    kernel = kernel / np.sum(kernel)  # Normalización
    
    return ifftshift(kernel)  # Centrado para FFT

def add_gaussian_noise(image, noise_std=0.01):
    """
    Agrega ruido Gaussiano
    noise_std: desviación estándar como fracción del valor máximo
    """
    max_val = np.max(image)
    noise = np.random.normal(0, noise_std * max_val, image.shape)
    return image + noise



def lucy_deconvolution(image, psf):
    """Algoritmo Lucy-Richardson optimizado"""
    # Preprocesamiento
    image = image.astype(np.float64)
    psf = psf.astype(np.float64)
    
    # Normalización de la imagen
    img_min, img_max = np.min(image), np.max(image)
    image_norm = (image - img_min) / (img_max - img_min)
    
    # Preparación PSF
    H = fftn(psf)
    H_conj = np.conj(H)
    
    # Inicialización
    J = image_norm.copy()
    last_J = np.zeros_like(J)
    
    for i in range(iterations):
        # Paso de convolución
        reblur = np.real(ifftn(H * fftn(J)))
        
        # Cálculo de ratio con protección numérica
        ratio = image_norm / (reblur + 1e-12)
        
        # Aplicar damping
        if damping > 0:
            ratio = np.minimum(ratio, 1 + damping)
            
            # plt.title('Ratuio')
            # plt.imshow(ratio, cmap='hot')
            # plt.colorbar()
            # plt.tight_layout()
            # plt.show()
        
        # Actualización
        last_J = J.copy()
        J = J * np.real(ifftn(H_conj * fftn(ratio)))
        
        # Restricción de positividad
        J = np.maximum(J, 0)
        
        # Monitorización
        if i % 10 == 0:
            delta = np.sum(np.abs(J - last_J)) / np.sum(J)
            print(f"Iter {i+1}/{iterations} - Cambio relativo: {delta:.2e}")
    
    # Reescalado a rango original
    return J * (img_max - img_min) + img_min


def direct_deconvolution(image, psf):
    """Deconvolución exacta para imágenes sin ruido"""
    # Transformada de Fourier
    G = fftn(image)
    H = fftn(psf)
    
    # Deconvolución en espacio Fourier: F = G / H
    # Con protección numérica para división por cero
    H_safe = np.where(np.abs(H) > 1e-12, H, 1e-12)
    F = G / H_safe
    
    # Volver al espacio real
    return np.real(ifftn(F))

def wiener_deconvolution(image, psf, snr_ratio=1e-6):
    """Filtro de Wiener para casos casi sin ruido"""
    G = fftn(image)
    H = fftn(psf)
    
    # Filtro de Wiener: F = G · H* / (|H|² + 1/SNR)
    H_conj = np.conj(H)
    wiener_filter = H_conj / (np.abs(H)**2 + 1/snr_ratio)
    
    F = G * wiener_filter
    return np.real(ifftn(F))

def pseudoinverse_deconvolution(image, psf):
    """Deconvolución vía pseudo-inversa (exacta para sin ruido)"""
    # Asumiendo condiciones de contorno periódicas
    # La convolución es multiplicación por matriz circulante
    n = image.size
    first_col = np.zeros(n)
    first_col[:psf.size] = psf.flatten()
    
    # Matriz de convolución circulante
    C = circulant(first_col)
    
    # Pseudo-inversa
    C_pinv = pinv(C)
    
    # Deconvolución: f = C⁺ g
    return (C_pinv @ image.flatten()).reshape(image.shape)


# ----------------------------------------------------------
# Ejecución completa con comparación a referencia
# ----------------------------------------------------------

# Parámetros
psf_radius = 50  # Radio en píxeles
k = 0  # Índice de imagen a procesar
iterations = 20
damping = 0.03

# 1. Cargar datos
all_images = np.load(f'PSFs_weighted_R{psf_radius}nm_L100nm512x512.npy')
convolve_image = all_images[k]
reference_image = np.load('PSFs_pount_L100nm512x512.npy')
original_image = reference_image[k]

# 2. Crear kernel
psf_kernel = create_centered_kernel(convolve_image.shape, radius=psf_radius)



# # 3. Verificación visual del kernel
# plt.figure(figsize=(15, 5))
# plt.subplot(131)
# plt.title('Perfil del Kernel (Horizontal)')
# plt.plot(psf_kernel[len(psf_kernel)//2, :], 'b-')
# plt.axvline(x=len(psf_kernel)//2, color='r', linestyle='--', label='Centro')
# plt.xlabel('Posición (píxeles)')
# plt.ylabel('Intensidad')
# plt.legend()
# plt.grid(True)

# plt.subplot(132)
# plt.title('Perfil del Kernel (Vertical)')
# plt.plot(psf_kernel[:, len(psf_kernel)//2], 'g-')
# plt.axvline(x=len(psf_kernel)//2, color='r', linestyle='--', label='Centro')
# plt.xlabel('Posición (píxeles)')
# plt.ylabel('Intensidad')
# plt.legend()
# plt.grid(True)

# plt.subplot(133)
# plt.title('Kernel (Vista 2D)')
# plt.imshow(fftshift(psf_kernel), cmap='hot')
# plt.colorbar()
# plt.tight_layout()
# plt.show()

# 4. Deconvolución
# Ejemplo
noisy_image = add_gaussian_noise(convolve_image, noise_std=0.009)
deconvolved_image = lucy_deconvolution(image=noisy_image, psf=psf_kernel)

# deconvolved_image = lucy_deconvolution(image=convolve_image, psf=psf_kernel)
# deconvolved_image = pseudoinverse_deconvolution(convolve_image, psf_kernel)
# deconvolved_image = wiener_deconvolution(convolve_image, psf_kernel, snr_ratio=1e8)# Con SNR muy alto (poco ruido)
# deconvolved_image = direct_deconvolution(convolve_image, psf_kernel)

# 5. CALCULAR ESCALA COMÚN PARA LOS TRES PRIMEROS PLOTS
# Encontrar los valores mínimos y máximos comunes entre las tres imágenes
vmin_common = min(
    np.percentile(convolve_image, 1),
    np.percentile(original_image, 1),
    np.percentile(deconvolved_image, 1)
)

vmax_common = max(
    np.percentile(convolve_image, 99),
    np.percentile(original_image, 99),
    np.percentile(deconvolved_image, 99)
)

print(f"Escala común: vmin={vmin_common:.4f}, vmax={vmax_common:.4f}")

# 6. Visualización de resultados comparativos CON ESCALA UNIFICADA
fig = plt.figure(figsize=(20, 6))
# GridSpec normal para las imágenes
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 0.02, 1, 0.02])

# Crear subplots para las imágenes
axes = []
axes.append(fig.add_subplot(gs[0, 0]))  # Imagen 1
axes.append(fig.add_subplot(gs[0, 1]))  # Imagen 2  
axes.append(fig.add_subplot(gs[0, 2]))  # Imagen 3
axes.append(fig.add_subplot(gs[0, 4]))  # Imagen 4

# Primeras tres imágenes
im0 = axes[0].imshow(convolve_image, cmap='gray', vmin=vmin_common, vmax=vmax_common)
axes[0].set_title('Imagen Convolucionada')
axes[0].axis('off')

im1 = axes[1].imshow(original_image, cmap='gray', vmin=vmin_common, vmax=vmax_common)
axes[1].set_title('Imagen de Referencia (Punto)')
axes[1].axis('off')

im2 = axes[2].imshow(deconvolved_image, cmap='gray', vmin=vmin_common, vmax=vmax_common)
axes[2].set_title('Resultado Deconvolución')
axes[2].axis('off')

# Cuarta imagen: diferencia
difference = deconvolved_image - original_image
im3 = axes[3].imshow(difference, cmap='coolwarm',
                     vmin=np.percentile(difference, 1),
                     vmax=np.percentile(difference, 99))
axes[3].set_title('Diferencia (Deconv - Referencia)')
axes[3].axis('off')

# BARRAS MÁS CORTAS: posición manual controlando altura
# [left, bottom, width, height] - ajustar bottom y height para acortar
bar_height = 0.55    # Altura de la barra (60% de la altura de la imagen)
bar_bottom = 0.25    # Margen inferior (20% desde abajo)

# Barra compartida (más corta)
cbar_ax = fig.add_axes([0.735, bar_bottom, 0.008, bar_height])
cbar = fig.colorbar(im2, cax=cbar_ax)
cbar.set_label('Intensidad', fontsize=10)

# Barra diferencia (más corta)
cbar_ax2 = fig.add_axes([0.895, bar_bottom, 0.008, bar_height])
cbar2 = fig.colorbar(im3, cax=cbar_ax2)
cbar2.set_label('Diferencia', fontsize=10)

plt.tight_layout()
plt.show()

# 7. Comparación cuantitativa
plt.figure(figsize=(12, 6))

# Perfiles centrales
center_line = convolve_image.shape[0] // 2
x = np.arange(convolve_image.shape[1])

plt.plot(x, convolve_image[center_line, :], 'b-', label=f'Convolucionada con R {psf_radius} nm', alpha=0.7)
plt.plot(x, original_image[center_line, :], 'k--', label='PSF moléc. única', linewidth=2)
plt.plot(x, deconvolved_image[center_line, :], 'r-', label='PSF Deconvolucionada', alpha=0.8)

plt.title('Comparación de Perfiles Centrales')
plt.xlabel('Posición (píxeles)')
plt.ylabel('Intensidad')
plt.legend()
plt.grid(True)
plt.show()

# # Métricas de calidad
# mse = np.mean((deconvolved_image - original_image)**2)
# psnr = 10 * np.log10(np.max(original_image)**2 / mse)
# ssim = compare_ssim(original_image, deconvolved_image, data_range=deconvolved_image.max() - deconvolved_image.min())

# print(f"\nMétricas de Calidad:")
# print(f"- MSE: {mse:.4f}")
# print(f"- PSNR: {psnr:.2f} dB")
# print(f"- SSIM: {ssim:.4f}")


# # Parámetros para guardar múltiples planos
# selected_indices = [0, 1, 2, 3]
# deconv_stack = []

# for k in selected_indices:
#     print(f"Procesando k={k}")
#     convolve_image = all_images[k]
#     psf_kernel = create_centered_kernel(convolve_image.shape, radius=psf_radius)
#     deconv = lucy_deconvolution(convolve_image, psf_kernel)
#     deconv_stack.append(deconv)

# # Convertir lista a array 3D (n_planes, height, width)
# deconv_array = np.stack(deconv_stack, axis=0)

# # Guardar en archivo .npy
# np.save(f'deconvoluciones_k{selected_indices[0]}-{selected_indices[-1]}.npy', deconv_array)
# print("Deconvoluciones guardadas en archivo .npy.")