"""
PSF-focused Aberration Sweep GIF Generator
Shows how PSF changes with different Zernike aberrations.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from zernike_psf_mtf import (
    make_pupil_grid,
    wavefront_from_coeffs,
    psf_from_wavefront,
    noll_to_nm,
)

ZERNIKE_NAMES = {
    1: "Piston",
    2: "Tilt X",
    3: "Tilt Y",
    4: "Defocus",
    5: "Astigmatism 45°",
    6: "Astigmatism 0°",
    7: "Coma X",
    8: "Coma Y",
    9: "Trefoil X",
    10: "Trefoil Y",
    11: "Spherical",
    12: "Secondary Astig X",
    13: "Secondary Astig Y",
}


def central_crop(data, zoom_frac=0.25):
    zoom_frac = np.clip(zoom_frac, 0.05, 1.0)
    size = int(data.shape[0] * zoom_frac)
    size = max(8, size - size % 2)
    start = data.shape[0] // 2 - size // 2
    end = start + size
    return data[start:end, start:end]


def create_psf_sweep_gif(
    zernike_indices=(4, 5, 6, 7, 8, 11),
    amplitude=0.5,
    frames_per_mode=60,
    grid_size=256,
    output_path="psf_sweep.gif",
    fps=30,
):
    x, y, r, theta, aperture = make_pupil_grid(grid_size)
    total_frames = len(zernike_indices) * frames_per_mode

    # Setup figure - single PSF panel
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(7, 7), facecolor='#0d1117')
    fig.subplots_adjust(left=0.05, right=0.95, top=0.88, bottom=0.12)

    # Initial PSF
    PSF0, _ = psf_from_wavefront(np.zeros_like(r), aperture, oversample=2)
    PSF_crop0 = central_crop(PSF0, 0.18)

    psf_im = ax.imshow(PSF_crop0, origin='lower', cmap='magma', vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])

    title_text = fig.suptitle('', fontsize=18, color='white', fontweight='bold')
    amp_text = fig.text(0.5, 0.04, '', ha='center', va='bottom', fontsize=13, color='#58a6ff')

    def update(frame):
        mode_idx = frame // frames_per_mode
        phase_in_mode = frame % frames_per_mode

        j = zernike_indices[mode_idx]
        n, m = noll_to_nm(j)
        mode_name = ZERNIKE_NAMES.get(j, f"Z{j}")

        t = phase_in_mode / frames_per_mode
        current_amp = amplitude * np.sin(2 * np.pi * t)

        coeffs = {j: current_amp}
        W = wavefront_from_coeffs(coeffs, r, theta)
        PSF, _ = psf_from_wavefront(W, aperture, oversample=2)

        PSF_crop = central_crop(PSF, 0.18)
        # Log scale for better visibility
        PSF_log = np.log10(PSF_crop + 1e-5)
        psf_im.set_data(PSF_log)
        psf_im.set_clim(-4, 0)

        title_text.set_text(f'PSF  —  Z{j} {mode_name}')
        amp_text.set_text(f'{current_amp:+.2f} waves')

        return psf_im, title_text, amp_text

    print(f"Creating {total_frames}-frame PSF animation...")
    anim = FuncAnimation(fig, update, frames=total_frames, interval=1000//fps, blit=False)

    print(f"Saving to {output_path}...")
    anim.save(output_path, writer=PillowWriter(fps=fps), dpi=120)
    print(f"Done! Saved to {output_path}")

    plt.close()


if __name__ == "__main__":
    create_psf_sweep_gif(
        zernike_indices=(4, 5, 6, 7, 8, 11),
        amplitude=0.6,
        frames_per_mode=60,
        grid_size=256,
        output_path="/Users/henry/Desktop/Simulations/zernike-wavefronts/psf_sweep.gif",
        fps=30,
    )
