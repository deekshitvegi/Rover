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
| Airbags | settled: lobes give way, shell does not touch the soil | clearance > 0 | base panel 463 mm above the soil, lobes compressed 171 mm | pass |
| Sun | one lunar morning: elevation never falls from shot to shot | rising | 22.0, 22.0, 22.4, 23.0, 28.0, 28.4 | pass |
| Sun | azimuth from latitude 8.3355 N | just south of east | 94.5, 94.5, 94.6, 94.7, 95.6, 95.7 | pass |
| Sun | apparent diameter / earthshine ratio / sky light | 0.53 deg / ~4e-5 / 0 | 0.53 deg / 4e-05 / 0 | pass |
| Physics | free-fall acceleration of the lander between bounces | 1.62 m/s2 | 1.620 m/s2 | pass |
| Physics | dust and pebbles | ballistic, 1.62 m/s2, no air | 1.62 m/s2, no haze volume | pass |
| Pit | bedrock opening, minor x major axis (outline is distorted on purpose) | 88 x 100 m, azimuth 170 | 91 x 101 m | pass |
| Pit | floor / wall foot below the plain | -125 m | -130 m lowest, wall ends at -125 m | pass |
| Pit | mare undulation | +-3-5 m | -2.4 to 2.8 m | pass |
| Pit | western conduit: width and undercut | >= 40 m wide, 35-50 m deep | 55 m wide, reaches 47 m behind the lip | pass |
| Pit | undercut of the N / E / S walls at the foot | 10-15 m on N, E; less on S | N 12 m, E 12 m, S 2 m | pass |
| Pit | mean funnel slope | 30-40 deg | 39 deg | pass |
| Film pit | bedrock opening, minor x major axis | 88 x 100 m | 91 x 102 m | pass |
| Film pit | outer floor / rubble mound crest (the wall mesh continues below the rubble) | -125 / about -107 m | -125 / -106 m | pass |
| Film pit | undercut at the foot N / E / S, conduit W | 10-15 / 10-15 / less / >= 35 m | 12 / 12 / -2 / 49 m | pass |
| Film pit | western conduit width | >= 40 m | 86 m | pass |
| Cave | conduit width / height at the rover | >= 40 m wide | 63 m / 30 m | pass |
| Cave | light sources: only the lamp on the DR, off until frame 18 | 1, dark before | 1 light, 60 deg cone, blend 0.3, world 0 | pass |
| Egress | every wheel supported from deck to soil, 640 sampled footprints | no unsupported footprint, steps < wheel radius / 4 | 0 unsupported, largest step 12 mm on a 156 mm wheel | pass |
| Stages | L00-L06 are independent copies | others unchanged | others unchanged | pass |
