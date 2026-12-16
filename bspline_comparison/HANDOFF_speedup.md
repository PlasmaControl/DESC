
## Added 19:30 UTC: a flaw in SplineConcentricGrid

NCSX degree 3 / 16 intervals / 3 Gauss points per interval / cut 0.5 reached volume
force error 2.07e-3 (Zernike L=24 re-solve 1.75e-3, stored 1.73e-3), surfaces within
5 mm, but iota is off by up to 2.4% near the axis and the force error at rho < 0.3 is
5-7x the Zernike one (5.3e-3 against 7.5e-4 at rho = 0.02). Likely cause: the grid's
poloidal count mres = ceil(M * rho / cut) ignores the spline support width. A function of
mode m whose support starts near the axis is kept if its support ends after cut*m/M, so at
radius rho modes up to about M * (rho + (degree+1)/intervals) / cut are present, far more
than the grid resolves (at rho = 0.05 the grid has 5 poloidal points, while modes up to
about m = 7 are present). Suggested fix: mres = ceil(M * min(1, (rho + (degree+1)/intervals) / cut)),
or derive it from the kept functions directly. Also 2 Gauss points per interval is too few:
degree 5 / 12 intervals / nq=2 fitted its own nodes to 9.7e-4 but was 0.18 between them.
