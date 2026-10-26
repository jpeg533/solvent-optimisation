import numpy as np
import matplotlib.pyplot as plt
import itertools
from scipy.spatial import ConvexHull


def are_points_collinear(P1, P2, P3):
    cross_product = np.cross(P2 - P1, P3 - P1)
    return np.allclose(cross_product, [0, 0, 0])


def get_sphere(points):
    if len(points[:,0]) == 2:
        if P1==P2:
            return None
        else:
            P1 = points[0,:]
            P2 = points[1,:]
            centre = (P1 + P2)/2
            radius = 0.5*np.sqrt(np.sum((P1 - P2)**2))
            return {"Centre": centre, "Radius": radius}

    elif len(points[:,0]) == 3:
        P1 = points[0,:]
        P2 = points[1,:]
        P3 = points[2,:]
        
        if are_points_collinear(P1, P2, P3):
            return None
        else: 
            A = np.linalg.norm(P2 - P1)
            B = np.linalg.norm(P3 - P1)
            C = np.linalg.norm(P3 - P2)
            area = 0.5 * np.linalg.norm(np.cross(P2 - P1, P3 - P1))
            radius = A * B * C / (4 * area)
            u = np.dot(P2 - P1, P2 - P1)
            v = np.dot(P3 - P1, P3 - P1)
            w = np.dot(P3 - P2, P3 - P2)
            centre = (u * (v + w - u) * P1 + v * (w + u - v) * P2 + w * (u + v - w) * P3) / (u * (v + w - u) + v * (w + u - v) + w * (u + v - w))
            return {"Centre": centre, "Radius": radius}

    else:
        P1 = points[0,:]
        P2 = points[1,:]
        P3 = points[2,:]
        P4 = points[3,:]

        # Check no three points are collinear
        for group in itertools.combinations(points, 3):
            check1 = group[0]
            check2 = group[1]
            check3 = group[2]
            if are_points_collinear(check1, check2, check3):
                return None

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


def point_in_sphere(point, sphere):
    centre = sphere["Centre"]
    diff = point - centre
    dist = np.sqrt(np.sum(diff**2))
    if dist < sphere["Radius"]:
        return True


def find_largest_excluding_circle(points_to_exclude, points_to_include):
    optimal_sphere = [{"Centre": None, "Radius": 0}]               # keep track of optimal sphere(s)
    for four_set in itertools.combinations(points_to_exclude, 4):
        four_points = np.array(four_set)
        circumsphere = get_sphere(four_points)
        if circumsphere:
            excluding_flag = 1                                         # 1 if sphere satisfies exclusion condition
            including_flag = 0                                         # 1 if sphere satisfies inclusion condition
            
            for point in points_to_exclude:
                if point_in_sphere(point, circumsphere):
                    excluding_flag = 0
                    break

            for point in points_to_include:
                if point_in_sphere(point, circumsphere):
                    including_flag += 1
                    if including_flag == 3:
                        break

            if (excluding_flag == 1) and (including_flag == 3):
                optimal_radius = optimal_sphere[0]['Radius']
            
                if circumsphere["Radius"] > optimal_radius:
                    optimal_sphere = [circumsphere]
                elif circumsphere["Radius"] == optimal_radius:
                        optimal_sphere.append(circumsphere)
    return optimal_sphere


def find_smallest_including_sphere(points_to_include):
    optimal_sphere = {"Centre": None, "Radius": np.inf}              # keep track of optimal sphere(s)
    set_sizes = [2, 3, 4]
    for n in set_sizes:
        for n_set in itertools.combinations(points_to_include, n):
            sphere_points = np.array(n_set)
            circumsphere = get_sphere(sphere_points)
            if circumsphere:
                including_flag = 1                                     # 1 if sphere satisfies inclusion condition

                for point in points_to_include:
                    if not point_in_sphere(point, circumsphere):
                        including_flag = 0
                        break

                if including_flag == 1:
                    return [optimal_sphere]

np.random.seed(17)

points = np.random.uniform(-1, 1, (50,3))
norms = np.linalg.norm(points, axis=1)
smallest_norm_indices = np.argsort(norms)[:10]
largest_norm_indeces = np.argsort(norms)[10:]

inner_points = points[smallest_norm_indices]
outer_points = points[largest_norm_indeces]

sphere_1 = find_largest_excluding_circle(outer_points, inner_points)
sphere_2 = find_smallest_including_sphere(inner_points)

# Define the center and radius of the sphere
center = sphere_1[0]["Centre"]  # Replace x_c, y_c, z_c with actual coordinates
radius = sphere_1[0]["Radius"]  # Replace r with the radius of the sphere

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

# Scatter the points on the plot
ax.scatter(inner_points[:, 0], inner_points[:, 1], inner_points[:, 2], color='g', s=50)
ax.scatter(outer_points[:, 0], outer_points[:, 1], outer_points[:, 2], color='r', s=50)

# Set plot limits for better visualization
max_range = radius * 1.5
ax.set_xlim(center[0] - max_range, center[0] + max_range)
ax.set_ylim(center[1] - max_range, center[1] + max_range)
ax.set_zlim(center[2] - max_range, center[2] + max_range)

plt.show()