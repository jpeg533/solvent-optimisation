import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def find_sphere(points):
    P1 = points[0,:]
    P2 = points[1,:]
    P3 = points[2,:]
    P4 = points[3,:]
    first_col = np.sum(points**2, axis=1).reshape(4,1)
    mat = np.hstack((first_col, points, np.ones((4,1))))

    A = np.linalg.det(mat[:,1:])
    B = np.linalg.det(np.delete(mat,1,axis=1))
    C = np.linalg.det(np.delete(mat,2,axis=1))
    D = np.linalg.det(np.delete(mat,3,axis=1))
    E = np.linalg.det(mat[:,:-1])

    if A == 0:
        return None

    else:
        centre = np.array([0.5*B/A, -0.5*C/A, 0.5*D/A])
        radius = np.sqrt(np.sum(centre**2) - E/A)
        return {"Centre": centre, "Radius": radius}


P1 = np.array([5, -6, 2])
P2 = np.array([3, -8, -8])
P3 = np.array([2, 2, 2])
P4 = np.array([-9, 1, 5])

points = np.vstack((P1, P2, P3, P4))

a = find_sphere(points)

# Define the center and radius of the sphere
center = a["Centre"]  # Replace x_c, y_c, z_c with actual coordinates
radius = a["Radius"]  # Replace r with the radius of the sphere

# Generate spherical coordinates
phi = np.linspace(0, np.pi, 100)        # azimuthal angle (0 to pi)
theta = np.linspace(0, 2 * np.pi, 100)  # polar angle (0 to 2*pi)
phi, theta = np.meshgrid(phi, theta)

# Convert spherical coordinates to Cartesian coordinates
x = center[0] + radius * np.sin(phi) * np.cos(theta)
y = center[1] + radius * np.sin(phi) * np.sin(theta)
z = center[2] + radius * np.cos(phi)

# Plot the sphere
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Surface plot
ax.plot_surface(x, y, z, color='b', alpha=0.6, rstride=5, cstride=5, edgecolor='k')

# Set plot limits to better visualize the sphere
max_range = radius * 1.5
ax.set_xlim(center[0] - max_range, center[0] + max_range)
ax.set_ylim(center[1] - max_range, center[1] + max_range)
ax.set_zlim(center[2] - max_range, center[2] + max_range)

# Labels
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

# Define some example points to scatter on the sphere (replace with your points)
scattered_points = points

# Scatter the points on the plot
ax.scatter(scattered_points[:, 0], scattered_points[:, 1], scattered_points[:, 2], color='r', s=50)

# Set plot limits for better visualization
max_range = radius * 1.5
ax.set_xlim(center[0] - max_range, center[0] + max_range)
ax.set_ylim(center[1] - max_range, center[1] + max_range)
ax.set_zlim(center[2] - max_range, center[2] + max_range)

# Labels
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

plt.show()
