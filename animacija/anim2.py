import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation

data = np.loadtxt('out.txt')
n_steps: int = data.shape[0]
n_bodies: int = data.shape[1]

x_indexes = np.arange(0, n_bodies, 3)
y_indexes = np.arange(1, n_bodies, 3)
z_indexes = np.arange(2, n_bodies, 3)

max_value = np.max(data)

time: int = 0

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

def update_graph(step):
    graph.set_data(data[step][x_indexes], data[step][y_indexes])
    graph.set_3d_properties(data[step][z_indexes])# type: ignore   
    title.set_text('time={}'.format(step))
    return title, graph,

graph, = ax.plot(data[0][0], data[0][1], data[0][1], linestyle="", marker="o")
ax.set(xlim3d=(-max_value, max_value), xlabel='X')
ax.set(ylim3d=(-max_value, max_value), ylabel='Y')
ax.set(zlim3d=(-max_value, max_value), zlabel='Z')
title = ax.set_title('3D')

ani = matplotlib.animation.FuncAnimation(fig, update_graph, n_steps-1, interval=1, blit=True, )

plt.show()
