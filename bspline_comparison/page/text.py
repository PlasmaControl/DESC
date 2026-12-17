S["COMMIT"] = "eebbc65 on bspline-highL-comparison"

S["LEDE"] = (
    "On three DESC examples stored at Zernike L=24, a degree-3 or degree-5 spline radial basis reaches about the same volume-averaged force error as Zernike L=24, but with about twice the modes, two to six times the solve time on the solver used here, and clearly worse surfaces and iota near the magnetic axis. "
    "On HELIOTRON started from the default guess, the spline solves end with four times the force error of Zernike and the axis 5 to 6 cm out of place, whether solved outright or by continuation."
)

S["NCSX"] = f"""<section>
  <h2>NCSX</h2>
  <p>Both spline runs reach the force error of the stored solution or close to it, but they need about twice the modes of Zernike L=24 and three to six times the time. The degree-5 run has the lowest volume-averaged force error of all, 1.6&times;10<sup>-3</sup>, yet its surfaces are up to 6 mm from the stored ones near the axis and its iota there is 3% off. Zernike L=16 is nearly as good as L=24 here and the fastest run.</p>
  {T["NCSX"]}
  <p class="note">The last two rows are the first attempts, kept because they show what goes wrong: with the cut at 1 the high-m modes lose too many radial functions, and with 2 Gauss points per interval the residual is tiny at the collocation nodes but large between them. Nodes is the size of the collocation grid.</p>
</section>"""

S["ARIES"] = f"""<section>
  <h2>ARIES-CS</h2>
  <p>The spline run has twice the force error of the Zernike re-solve and its surfaces sit up to 1 cm from the stored ones through most of the radius, against 1.4 mm for Zernike. Both runs stopped at the iteration limit; the spline one may simply be further from converged.</p>
  {T["ARIES"]}
</section>"""

S["HELIOTRON"] = f"""<section>
  <h2>HELIOTRON from the default initial guess</h2>
  <p>Zernike L=24 reaches the stored solution from DESC's default initial guess both ways, with surfaces within 2 mm of the stored ones; outright and continuation take the same 20 minutes. The spline runs stop at four times the force error, and near the axis their surfaces are about 5 cm from the stored ones. Continuation did not help the spline: it ends at nearly the same force error and the same axis error as the outright solve, after more than twice the time. Away from the axis the spline surfaces agree to within 2 mm from &rho; = 0.6 out.</p>
  {T["HELIOTRON"]}
  <ul>
    <li><b>Zernike continuation</b> is <code>solve_continuation_automatic</code> with its defaults (pressure step 0.5, boundary step 0.25, second-order perturbations): a vacuum tokamak at increasing poloidal resolution, then the pressure, then the 3D shape, 10 solves in all.</li>
    <li><b>Spline continuation.</b> Continuation is not implemented for the spline basis, and a spline equilibrium cannot change resolution, so the steps all run at full resolution. First the vacuum tokamak (the axisymmetric part of the boundary, zero pressure) is solved from the default guess. Then the pressure is added in two steps of 0.5 with DESC's <code>_add_pressure</code>, without perturbation (a first- or second-order perturbation runs out of the 15 GB of memory at this size). Then the 3D shape is added in four steps of 0.25: at each step the change in each boundary mode is carried into the interior scaled by &rho;<sup>|m|</sup>, fitted into the basis with <code>set_initial_guess</code>, and solved. DESC's own <code>_add_shaping</code> without perturbation gave non-nested surfaces and kept halving the step, which is why the shape is blended in this way instead. Each solve is limited to 100 iterations.</li>
  </ul>
</section>"""

S["FIGNOTE"] = "The spline curves sit above Zernike most of the way in and rise towards the axis, where the Zernike curves follow the stored solution. Near the edge all runs agree."

S["LESSONS"] = """<section>
  <h2>What the runs show</h2>
  <ul>
    <li><b>Mode count.</b> At the same force error the splines need 2 to 2.2 times the modes of Zernike L=24 (2931 to 3179 against 1443) and 3.7 times the collocation nodes. Zernike L=16, with 1305 modes, is within 5% of L=24 on NCSX, so these examples do not need much radial resolution in the first place.</li>
    <li><b>Collocation.</b> With the &rho;<sup>m</sup> prefactor, 2 Gauss points per interval are not enough for degree 3 or 5. The degree-5 NCSX run at 2 points had a force error of 9.7&times;10<sup>-4</sup> on its own nodes and 0.18 on the quadrature grid. 3 points for degree 3 and 4 for degree 5 remove this, and are what the tables use.</li>
    <li><b>Radial cut.</b> Fitting the stored NCSX solution into the spline basis without solving gives a force error of 0.32 with the cut at 1, 0.038 at 0.5 and 0.038 at 0.25. A cut of 0.5 keeps the accuracy and still removes about a third of the radial functions.</li>
    <li><b>Near the axis.</b> Every spline solve is worse than Zernike close to the axis: on NCSX the force error at &rho; = 0.02 is 1.6 to 5.3&times;10<sup>-3</sup> against 7.5&times;10<sup>-4</sup>, iota there is 2 to 3% off, and on HELIOTRON the axis itself ends up 5 cm away. One cause is known: the reduced poloidal grid inside &rho; &lt; cut is sized from the node's own radius, so the first interval gets too few poloidal points for modes whose functions still reach it from the next interval. The speed-up branch has a fix for this; none of the runs here include it. HELIOTRON's axis error appeared in the earlier study without any cut as well, so the grid may not be the only cause.</li>
    <li><b>Time.</b> All spline runs here use the solver as it was before the speed-up work (grouped JVP Jacobian, banded Cholesky, block-wise constraint null space), at 50 to 105 s per iteration against 18 to 21 s for Zernike L=24. The speed-up branch reports degree 5 with 16 intervals tying Zernike L=24 in time and force error on NCSX after factoring the Jacobian through the basis and reworking the block solves; that was measured there and not repeated here.</li>
  </ul>
</section>"""

S["VERDICT"] = """<section class="verdict">
  <h2>Where this leaves the spline basis</h2>
  <p>On these examples the spline basis does not yet give high radial resolution more cheaply than Zernike. It needs about twice the modes for the same force error, it is less accurate near the axis, and with the solver used here each iteration costs two and a half to six times as much. The examples also need less radial resolution than L=24: Zernike L=16 matches L=24 on NCSX with fewer modes and less time.</p>
  <p>Two things could change this. The speed-up branch reports degree 5 with 16 intervals tying Zernike L=24 in time on NCSX, which would remove most of the time gap. The near-axis grid fix on that branch may reduce the axis errors, but HELIOTRON's axis error also appeared without any radial cut in the earlier study. Neither is included in the runs on this page.</p>
</section>"""
