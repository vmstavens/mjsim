# GelSight Mini collision meshes

`gsmini_shell.obj` is the supplied GelSight CAD mesh. Its OBJ header identifies
GelSight as the author and Creo as the originating system. It remains the
visual mesh; its dimensions are in millimetres.

The two small collision meshes were derived from that OBJ without changing the
source asset. The rounded top and its side faces were separated from the case
by connected components and their coordinates in the source frame: the gel
components occupy approximately x = −12.88 to 12.38 mm, y = −10.88 to
9.88 mm and z = −23.25 to −19.25 mm. All remaining faces form the case. Each
set was reduced to its convex hull and saved as:

- `gsmini_gel_collision.obj`: the curved outer gel and its side faces.
- `gsmini_case_collision.obj`: the remaining case geometry.

MuJoCo's standard mesh collision uses convex hulls; the separate hulls make the
gel independently tunable and preserve its curved outer surface, but the case
hull fills in concavities such as openings. These geometries, the contact
parameters, and the optical model are approximations, not measured GelSight
Mini material properties.
