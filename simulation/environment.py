"""
Environment module: defines the map, obstacles, and landmarks.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from shapely.geometry import Polygon, Point, LineString, box
from shapely.ops import unary_union


@dataclass
class Landmark:
    """A point landmark in the environment."""
    id: int
    x: float
    y: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass
class Obstacle:
    """A polygonal obstacle defined by vertices."""
    vertices: List[Tuple[float, float]]
    _polygon: Polygon = field(init=False, repr=False)

    def __post_init__(self):
        self._polygon = Polygon(self.vertices)

    @property
    def polygon(self) -> Polygon:
        return self._polygon

    def contains(self, x: float, y: float) -> bool:
        return self._polygon.contains(Point(x, y))

    def get_corners(self) -> List[Tuple[float, float]]:
        """Return the corner points of this obstacle."""
        return list(self._polygon.exterior.coords)[:-1]  # Exclude closing point


class Environment:
    """
    2D rectangular environment with polygonal obstacles and point landmarks.
    """

    def __init__(
        self,
        width: float = 20.0,
        height: float = 15.0,
        obstacles: Optional[List[Obstacle]] = None,
        landmarks: Optional[List[Landmark]] = None,
        auto_landmarks_from_corners: bool = True
    ):
        self.width = width
        self.height = height
        self.obstacles = obstacles or []
        self.landmarks = landmarks or []
        self.boundary = box(0, 0, width, height)

        # Create combined obstacle geometry for efficient collision checks
        self._update_obstacle_union()

        # Auto-generate landmarks from obstacle corners if requested
        if auto_landmarks_from_corners and not self.landmarks:
            self._generate_landmarks_from_corners()

    def _update_obstacle_union(self):
        """Update the combined obstacle geometry."""
        if self.obstacles:
            self._obstacle_union = unary_union([o.polygon for o in self.obstacles])
        else:
            self._obstacle_union = Polygon()

    def _generate_landmarks_from_corners(self):
        """Generate landmarks from obstacle corners."""
        landmark_id = 0
        for obstacle in self.obstacles:
            for x, y in obstacle.get_corners():
                self.landmarks.append(Landmark(id=landmark_id, x=x, y=y))
                landmark_id += 1

    def add_obstacle(self, obstacle: Obstacle):
        """Add an obstacle to the environment."""
        self.obstacles.append(obstacle)
        self._update_obstacle_union()

    def add_landmark(self, x: float, y: float) -> Landmark:
        """Add a landmark and return it."""
        landmark_id = len(self.landmarks)
        landmark = Landmark(id=landmark_id, x=x, y=y)
        self.landmarks.append(landmark)
        return landmark

    def is_valid_position(self, x: float, y: float, radius: float = 0.0) -> bool:
        """
        Check if a position is valid (inside boundary and not colliding with obstacles).

        Args:
            x, y: Position to check
            radius: Optional radius for circular robot collision check
        """
        # Check boundary
        if x - radius < 0 or x + radius > self.width:
            return False
        if y - radius < 0 or y + radius > self.height:
            return False

        # Check obstacle collision
        if radius > 0:
            robot_circle = Point(x, y).buffer(radius)
            return not robot_circle.intersects(self._obstacle_union)
        else:
            return not self._obstacle_union.contains(Point(x, y))

    def line_intersects_obstacle(
        self,
        x1: float, y1: float,
        x2: float, y2: float
    ) -> Tuple[bool, Optional[Tuple[float, float]]]:
        """
        Check if a line segment intersects any obstacle.

        Returns:
            (intersects, intersection_point): Whether intersection occurs and where
        """
        line = LineString([(x1, y1), (x2, y2)])

        if not line.intersects(self._obstacle_union):
            return False, None

        intersection = line.intersection(self._obstacle_union)

        # Get the closest intersection point to the start
        if intersection.is_empty:
            return False, None

        if intersection.geom_type == 'Point':
            return True, (intersection.x, intersection.y)
        elif intersection.geom_type == 'MultiPoint':
            # Find closest point to start
            min_dist = float('inf')
            closest = None
            for pt in intersection.geoms:
                dist = (pt.x - x1)**2 + (pt.y - y1)**2
                if dist < min_dist:
                    min_dist = dist
                    closest = (pt.x, pt.y)
            return True, closest
        elif intersection.geom_type == 'LineString':
            # Return the start of the intersection
            coords = list(intersection.coords)
            return True, coords[0]
        else:
            # For other geometries, get the nearest point
            return True, None

    def ray_cast(
        self,
        x: float, y: float,
        angle: float,
        max_range: float
    ) -> float:
        """
        Cast a ray from (x, y) in direction angle and return distance to obstacle.

        Args:
            x, y: Ray origin
            angle: Ray direction in radians
            max_range: Maximum ray length

        Returns:
            Distance to nearest obstacle (or max_range if no hit)
        """
        # Calculate ray endpoint
        end_x = x + max_range * np.cos(angle)
        end_y = y + max_range * np.sin(angle)

        # Check boundary intersections
        ray = LineString([(x, y), (end_x, end_y)])

        # Combine obstacles with boundary for intersection check
        boundary_ring = LineString(self.boundary.exterior.coords)

        min_dist = max_range

        # Check obstacle intersection
        if ray.intersects(self._obstacle_union):
            intersection = ray.intersection(self._obstacle_union.boundary)
            if not intersection.is_empty:
                if intersection.geom_type == 'Point':
                    dist = np.sqrt((intersection.x - x)**2 + (intersection.y - y)**2)
                    min_dist = min(min_dist, dist)
                elif intersection.geom_type in ('MultiPoint', 'GeometryCollection'):
                    for geom in intersection.geoms:
                        if geom.geom_type == 'Point':
                            dist = np.sqrt((geom.x - x)**2 + (geom.y - y)**2)
                            min_dist = min(min_dist, dist)

        # Check boundary intersection
        if ray.intersects(boundary_ring):
            intersection = ray.intersection(boundary_ring)
            if not intersection.is_empty:
                if intersection.geom_type == 'Point':
                    dist = np.sqrt((intersection.x - x)**2 + (intersection.y - y)**2)
                    min_dist = min(min_dist, dist)
                elif intersection.geom_type in ('MultiPoint', 'GeometryCollection'):
                    for geom in intersection.geoms:
                        if geom.geom_type == 'Point':
                            dist = np.sqrt((geom.x - x)**2 + (geom.y - y)**2)
                            min_dist = min(min_dist, dist)

        return min_dist

    def get_state(self) -> dict:
        """Return serializable state for visualization."""
        return {
            "width": self.width,
            "height": self.height,
            "obstacles": [
                {"vertices": o.vertices} for o in self.obstacles
            ],
            "landmarks": [
                {"id": lm.id, "x": lm.x, "y": lm.y} for lm in self.landmarks
            ]
        }


def create_default_environment() -> Environment:
    """Create a default environment with some obstacles."""
    obstacles = [
        # Central obstacle
        Obstacle(vertices=[(8, 6), (12, 6), (12, 9), (8, 9)]),
        # Left obstacle
        Obstacle(vertices=[(2, 10), (4, 10), (4, 13), (2, 13)]),
        # Right obstacle
        Obstacle(vertices=[(15, 2), (18, 2), (18, 5), (15, 5)]),
        # L-shaped obstacle
        Obstacle(vertices=[(3, 2), (6, 2), (6, 3), (4, 3), (4, 5), (3, 5)]),
    ]

    return Environment(
        width=20.0,
        height=15.0,
        obstacles=obstacles,
        auto_landmarks_from_corners=True
    )
