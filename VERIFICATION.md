# Measured conformance

Written by `scripts/08_verify.py` from the evaluated geometry. Sampled checks on a visual model: they say nothing about landing survival, anchoring capacity, actuator ratings or the 10 kg mass limit.

| | Check | Target | Measured | |
|---|---|---|---|---|
| Rover | travel envelope PR carrying DR (m) | 0.4820 x 0.4973 x 0.3233 | 0.4819 x 0.4972 x 0.3230 | pass |
| Rover | wheels on the ground plane (m) | 0 | 0.0003 | pass |
| Tether | drum on the DR holds the mission tether | 180-200 m | 200 m of 1.5 mm line, 453 cm3, wound radius 42.3 mm of 44.5 mm flange | pass |
| Lander | closed at 109.4712 deg: the three petal tips meet at the apex | 0 mm | 0.000 mm | pass |
| Lander | internal dihedral when closed | 70.53 deg | 70.53 deg | pass |
| Lander | closest approach of the stowed rover to a closed panel's mid-plane | > 17 mm half thickness | 133 mm | pass |
| Lander | stowed apron stays clear of the rover's bounding box | no vertex inside | 0 inside | pass |
| Lander | 0 deg = petals flat outward, coplanar with the base | 0 mm | 0.000 mm | pass |
| Lander | actuator housings stay fixed while the petals turn | no motion | no motion | pass |
| Airbags | continuous skins, one per face incl. the underside, six lobes each | 4 | 4 skins, 6 lobes each | pass |
| Airbags | inflated skin stays outside its panel | > 17 mm from mid-plane | 19.0 mm | pass |
| Airbags | settled: lobes give way, shell does not touch the soil | clearance > 0 | base panel set 463 mm above the soil, lowest fabric point -5 mm from it | pass |
| Sun | one lunar morning: elevation never falls from shot to shot | rising | 22.0, 22.0, 22.4, 23.0, 28.0, 28.4 | pass |
| Sun | azimuth from latitude 8.3355 N | just south of east | 94.5, 94.5, 94.6, 94.7, 95.6, 95.7 | pass |
| Sun | apparent diameter / earthshine ratio / sky light | 0.53 deg / ~4e-5 / 0 | 0.53 deg / 4e-05 / 0 | pass |
| Physics | free-fall acceleration of the lander between bounces | 1.62 m/s2 | 1.620 m/s2 | pass |
| Physics | dust grains followed in the landing shot: vertical and sideways acceleration | -1.62 and 0 m/s2 (no air drag) | -1.62 and 0.00 m/s2, 42866 grains | pass |
| Physics | haze, smoke or fog in the landing shot | none: vacuum | 0 volumes | pass |
| Pit | bedrock opening, minor x major axis (outline is distorted on purpose) | 88 x 100 m, azimuth 170 | 90 x 100 m | pass |
| Pit | floor / wall foot below the plain | -125 m | -130 m lowest, wall ends at -126 m | pass |
| Pit | mare undulation, extremes (98 % of the plain) | +-3-5 m | -3.5 to 4.5 m (-2.4 to 2.8 m) | pass |
| Pit | western conduit: width and undercut | >= 40 m wide, 35-50 m deep | 60 m wide, reaches 48 m behind the lip | pass |
| Pit | undercut of the N / E / S walls at the foot | 10-15 m on N, E; less on S | N 11 m, E 12 m, S 2 m | pass |
| Pit | mean funnel slope | 30-40 deg | 39 deg | pass |
| Film pit | bedrock opening, minor x major axis | 88 x 100 m | 91 x 102 m | pass |
| Film pit | outer floor / rubble mound crest (the wall mesh continues below the rubble) | -125 / about -107 m | -125 / -106 m | pass |
| Film pit | undercut at the foot N / E / S, conduit W | 10-15 / 10-15 / less / >= 35 m | 12 / 12 / -2 / 49 m | pass |
| Film pit | western conduit width | >= 40 m | 86 m | pass |
| Cave | conduit width / height at the rover | >= 40 m wide | 68 m / 43 m | pass |
| Cave | light sources: only the lamp on the DR, off until frame 18 | 1 light; 0 W before frame 18; black sky | 1 light, 60 deg cone, blend 0.3; 0 W before, on at 18: yes; sky 0 | pass |
| Egress | every wheel supported from deck to soil, 640 sampled footprints | no unsupported footprint, steps < wheel radius / 4 | 0 unsupported, largest step 12 mm on a 156 mm wheel | pass |
| Stages | L00-L06 are independent copies | others unchanged | others unchanged | pass |
| Contact | S4_Traverse: lowest point of every wheel against the soil, frames 20, 70 | touching, pressed in by up to 20 mm | 4 to 10 mm deep, 8 wheel positions; wheels of the carried DR 157 mm or more above it | pass |
| Contact | S5_Rim: lowest point of every wheel against the soil, frames 1, 40, 80, 108 | touching, pressed in by up to 20 mm | 4 to 11 mm deep, 24 wheel positions | pass |
| Tether | S5_Rim: the line ends at the guide of the moving descender, every third frame | gap up to 3 mm | 2.1 mm at most, 37 frames | pass |
| Tether | S6_Descent: the line ends at the guide of the moving descender, every third frame | gap up to 3 mm | 2.1 mm at most, 29 frames | pass |
| Tether | S6_Descent: the loaded line is straight, bends only over rock it touches, and never cuts into it (last 2.2 m) | gap at every bend up to 5 mm, never negative | 2.0 to 3.9 mm at 26 bends, smallest gap anywhere 2.0 mm | pass |
| Contact | S7_Cave: lowest point of every wheel against the soil, frames 20, 60, 95 | touching, pressed in by up to 20 mm | 2 to 18 mm deep, 6 wheel positions | pass |
| Tether | S7_Cave: the line ends at the guide of the moving descender, every third frame | gap up to 3 mm | 2.0 mm at most, 33 frames | pass |
