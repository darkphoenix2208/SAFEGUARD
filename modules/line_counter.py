import logging
import math

from collections import defaultdict

logger = logging.getLogger(__name__)


class LineCounter:
    """Enhanced line crossing counter for entry/exit tracking"""
    
    def __init__(self, line_start, line_end, buffer_zone=20, min_confidence_frames=3):
        self.line_start = line_start
        self.line_end = line_end
        self.buffer_zone = buffer_zone  # Pixels around line for detection zone
        self.min_confidence_frames = min_confidence_frames  # Minimum frames to confirm crossing
        
        # Track object states
        self.object_states = defaultdict(lambda: {
            'previous': None,
            'stable_side': 0,
            'touched_gate': False,
            'last_seen_frame': 0
        })
        
        self.entry_count = 0
        self.exit_count = 0
        self.frame_count = 0
        # Calculate line properties
        self._calculate_line_properties()
        
    def _calculate_line_properties(self):
        """Calculate line equation and normal vector"""
        self.line_vec = (
            self.line_end[0] - self.line_start[0],
            self.line_end[1] - self.line_start[1]
        )
        self.line_length = math.sqrt(self.line_vec[0]**2 + self.line_vec[1]**2)
        
        # Normalized line vector
        if self.line_length > 0:
            self.line_unit = (
                self.line_vec[0] / self.line_length,
                self.line_vec[1] / self.line_length
            )
            # Normal vector (perpendicular to line, pointing "right" of line direction)
            self.normal_vec = (-self.line_unit[1], self.line_unit[0])
        else:
            self.line_unit = (1, 0)
            self.normal_vec = (0, 1)
    
    def _point_to_line_distance(self, point):
        """Calculate signed distance from point to line"""
        x, y = point
        x1, y1 = self.line_start
        
        # Vector from line start to point
        to_point = (x - x1, y - y1)
        
        # Signed distance (positive on one side, negative on other)
        return (to_point[0] * self.normal_vec[0] + to_point[1] * self.normal_vec[1])
    
    def _get_line_side(self, point):
        """Get which side of line the point is on (-1, 0, or 1)"""
        distance = self._point_to_line_distance(point)
        if abs(distance) < 2:  # Very close to line
            return 0
        return 1 if distance > 0 else -1
    
    def _is_near_line(self, point):
        """Check if point is within buffer zone of the line"""
        return abs(self._point_to_line_distance(point)) <= self.buffer_zone
    
    def _line_segment_intersection(self, p1, p2):
        """Check if line segment p1-p2 intersects with counting line"""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = self.line_start
        x4, y4 = self.line_end
        
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-10:
            return False
            
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
        
        return 0 <= t <= 1 and 0 <= u <= 1
    
    def update(self, objects_info):
        """Update line crossing counts with enhanced detection"""
        self.frame_count += 1
        current_object_ids = set()
        
        for object_id_str, info in objects_info.items():
            object_id = int(object_id_str)
            current_object_ids.add(object_id)
            
            centroid = info['centroid']
            state = self.object_states[object_id]
            
            previous = state['previous']
            state['previous'] = centroid
            state['last_seen_frame'] = self.frame_count
            if previous is not None and self._line_segment_intersection(previous, centroid):
                state['touched_gate'] = True

            # A person can pause on the gate for many frames. Only commit
            # a transition once they leave the two-pixel neutral band.
            side = self._get_line_side(centroid)
            if side == 0:
                continue
            crossed = state['touched_gate'] and state['stable_side'] == -side
            state['stable_side'] = side
            state['touched_gate'] = False

            # Each transition ends at the current observation, so it can
            # only fire once. A return outside the gate must allow re-entry.
            if crossed:
                direction = 'entry' if side == 1 else 'exit'
                if direction == 'entry':
                    self.entry_count += 1
                else:
                    self.exit_count += 1
                logger.info("%s detected for object %s at frame %s",
                            direction.upper(), object_id, self.frame_count)

        # Clean up old objects that haven't been seen recently
        self._cleanup_old_objects(current_object_ids)
    
    def _cleanup_old_objects(self, current_object_ids, max_frames_absent=30):
        """Remove tracking data for objects not seen recently"""
        objects_to_remove = []
        
        for object_id, state in self.object_states.items():
            if (object_id not in current_object_ids and 
                self.frame_count - state['last_seen_frame'] > max_frames_absent):
                objects_to_remove.append(object_id)
        
        for object_id in objects_to_remove:
            del self.object_states[object_id]
    
    def reset_counts(self):
        """Reset all counts and tracked objects"""
        self.entry_count = 0
        self.exit_count = 0
        self.object_states.clear()
        self.frame_count = 0
    
    def get_counts(self):
        """Get current entry and exit counts"""
        return {
            'entries': self.entry_count,
            'exits': self.exit_count,
            'net': self.entry_count - self.exit_count
        }
    
    def set_line(self, line_start, line_end):
        """Update the counting line position"""
        self.line_start = line_start
        self.line_end = line_end
        self._calculate_line_properties()
        # Reset tracking when line changes
        self.reset_counts()

# Usage example:
"""
# Initialize line counter
line_start = (100, 200)  # Start point of counting line
line_end = (400, 200)    # End point of counting line
counter = LineCounter(line_start, line_end, buffer_zone=25, min_confidence_frames=2)

# In your tracking loop:
objects_info = {
    "1": {
        "centroid": (250, 180),
        "positions_history": [...] # This parameter is now handled internally
    }
}

counter.update(objects_info)
counts = counter.get_counts()
print(f"Entries: {counts['entries']}, Exits: {counts['exits']}, Net: {counts['net']}")
"""