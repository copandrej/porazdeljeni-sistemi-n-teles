import vpython as vp
import numpy as np

# pars; je treba prilagodit glede na št. teles, pa ostale parametre v ser2.c da lepo zgleda
data_range: int = 100
sphere_radius: float = 0.2  # to bo kasneje def. glede na maso telsa
fps: int = 30               # delta_t v ser2.c če hošeš več fps za isti speed

# Load data from file
data = np.loadtxt('out.txt')
#data = np.loadtxt('data/n=1000.txt')

n_steps = data.shape[0]
n_bodies = data.shape[1]

# Normalize data
data /= np.max(data[0, :])
data *= data_range

# Set up canvas
scene = vp.canvas(title='Simulacija N teles')
scene.range = data_range
vp.canvas(width=1920, height=1080)  # FullHD

# Create spheres for each body
spheres = []
for i in range(n_bodies // 3):
    s = vp.sphere(pos=vp.vector(data[0][i*3], data[0][i*3+1],
                          data[0][i*3+2]), radius=sphere_radius)
    spheres.append(s)

# vars
time: int = 0

# animation loop
while True:
    vp.rate(fps)

    for i, s in enumerate(spheres):
        s.pos = vp.vector(data[time][i*3], data[time][i*3+1], data[time][i*3+2])

    time += 1   
    if time == n_steps:
        time = 0
