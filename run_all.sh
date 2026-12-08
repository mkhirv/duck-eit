#!/bin/zsh
# Reproduces all figures and numbers of the numerical example (Section 6) of the manuscript.
# The figures are copied to manuscript_figures/ with the file names of the manuscript, and the
# numbers of Sections 6.4-6.6 are written to experiments/numerics_summary.txt.
set -e
export MPLBACKEND=Agg
D=${0:A:h}

# The meshes (Figure 6.1); mesh/make_duck.py (gmsh) is needed only to regenerate the meshes
cd $D/mesh && python3 plot_meshes.py

# Stage 1 (enclosing ball), the zoom ball, and Stage 2 (zoom ball)
for s in 1 2; do
    cd $D/reconstruction && python3 design_currents.py $s
    cd $D/measurement && python3 reference_coefficients.py $s && python3 measure.py $s
    cd $D/reconstruction && python3 reconstruct.py $s
    if [ $s = 1 ]; then python3 zoom_ball.py; fi
done

# The current patterns (Figure 6.2) and the noiseless reconstructions (Figures 6.3 and 6.4)
cd $D/reconstruction
for s in 1 2; do python3 plot_currents.py $s; python3 plot_slice.py $s; done

# Noise propagation, the noisy two-stage reconstruction and the support violation (Sections 6.4-6.6)
cd $D/experiments && python3 stability_experiments.py

# The figures with the file names of the manuscript
F=$D/manuscript_figures
mkdir -p $F
cp $D/mesh/duck_meshes.png $F/
cp $D/reconstruction/Figures/stage1/currents/current_1.png $F/current_1.png
cp $D/reconstruction/Figures/stage1/currents/current_3.png $F/current_3.png
cp $D/reconstruction/Figures/stage2/currents/current_3.png $F/zoom_current_3.png
cp $D/reconstruction/Figures/stage1/slice.png $F/slice_noiseless.png
cp $D/reconstruction/Figures/stage2/slice.png $F/zoom_noiseless.png
cp $D/experiments/Figures/noise_propagation.pdf $D/experiments/Figures/noisy_two_stage.pdf $D/experiments/Figures/support_violation.pdf $F/
echo "Done: the figures are in manuscript_figures/, the numbers in experiments/numerics_summary.txt"
