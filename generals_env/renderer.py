import os
import numpy as np

# Try to import pygame, handle headless environment fallback gracefully
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

class GeneralsRenderer:
    def __init__(self, height: int, width: int, cell_size: int = 40):
        self.height = height
        self.width = width
        self.cell_size = cell_size
        self.screen_width = width * cell_size
        self.screen_height = height * cell_size
        
        self.screen = None
        self.font = None
        self.clock = None
        
        # Color definitions (RGB)
        self.COLOR_BG = (238, 238, 238)
        self.COLOR_GRID = (204, 204, 204)
        self.COLOR_MOUNTAIN = (170, 170, 170)
        self.COLOR_NEUTRAL_CITY = (150, 150, 150)
        
        self.COLOR_P0 = (33, 150, 243)       # Blue
        self.COLOR_P0_LIGHT = (144, 202, 249) # Light Blue
        self.COLOR_P1 = (244, 67, 54)        # Red
        self.COLOR_P1_LIGHT = (239, 154, 154) # Light Red
        
        self.COLOR_FOG = (50, 50, 50, 100)   # Fog of war dark layer
        
    def _init_pygame(self):
        if not PYGAME_AVAILABLE:
            raise RuntimeError("pygame is not installed. Run `pip install pygame`.")
            
        if self.screen is None:
            # For headless rendering, we can configure dummy video driver before init
            if "SDL_VIDEODRIVER" not in os.environ and not pygame.display.get_init():
                # Check if we have an active display
                try:
                    pygame.display.init()
                except pygame.error:
                    # Headless mode fallback
                    os.environ["SDL_VIDEODRIVER"] = "dummy"
                    pygame.display.init()
                    
            pygame.font.init()
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("Generals.io RL Simulation")
            self.font = pygame.font.SysFont("Arial", int(self.cell_size * 0.45), bold=True)
            self.clock = pygame.time.Clock()

    def render(self, state, mode: str = "human", perspective: int = None):
        """
        Renders the current game state.
        state: State namedtuple or gym observation dict (if using perspective)
        mode: "human" or "rgb_array"
        perspective: None (spectator view), 0 (Player 0's view with fog), 1 (Player 1's view with fog)
        """
        self._init_pygame()
        
        # Convert state arrays to numpy for rendering
        troops = np.array(state.grid_troops)
        owners = np.array(state.grid_owners)
        types = np.array(state.grid_types)
        
        # Determine visibility mask
        # If perspective is active, apply fog of war
        vis_mask = np.ones((self.height, self.width), dtype=bool)
        if perspective is not None:
            # We calculate visibility using the helper
            vis_mask = self._get_visibility_mask(owners, perspective)
            
        self.screen.fill(self.COLOR_BG)
        
        # Draw grid cells
        for r in range(self.height):
            for c in range(self.width):
                x = c * self.cell_size
                y = r * self.cell_size
                rect = pygame.Rect(x, y, self.cell_size, self.cell_size)
                
                # Check if cell is visible
                is_visible = vis_mask[r, c]
                
                # Draw cell background base on owner and type
                owner = owners[r, c]
                cell_type = types[r, c]
                
                if not is_visible:
                    # Under fog of war
                    if cell_type == 1:
                        # Mountains are visible even under fog, but shown darker
                        pygame.draw.rect(self.screen, (100, 100, 100), rect)
                        self._draw_mountain(x, y)
                    elif cell_type == 2:
                        # Cities are visible as shapes under fog
                        pygame.draw.rect(self.screen, (110, 110, 110), rect)
                        self._draw_castle(x, y)
                    else:
                        # Other tiles are pitch black/grey fog
                        pygame.draw.rect(self.screen, (120, 120, 120), rect)
                else:
                    # Visible cell
                    if owner == 0:
                        pygame.draw.rect(self.screen, self.COLOR_P0, rect)
                    elif owner == 1:
                        pygame.draw.rect(self.screen, self.COLOR_P1, rect)
                    else:
                        # Neutral tile
                        if cell_type == 1:
                            pygame.draw.rect(self.screen, self.COLOR_MOUNTAIN, rect)
                        elif cell_type == 2:
                            pygame.draw.rect(self.screen, self.COLOR_NEUTRAL_CITY, rect)
                        else:
                            pygame.draw.rect(self.screen, self.COLOR_BG, rect)
                            
                    # Draw grid lines
                    pygame.draw.rect(self.screen, self.COLOR_GRID, rect, 1)
                    
                    # Draw icons and numbers
                    if cell_type == 1: # Mountain
                        self._draw_mountain(x, y)
                    elif cell_type == 2: # City
                        self._draw_castle(x, y)
                        self._draw_text(str(troops[r, c]), x, y)
                    elif cell_type == 3 or cell_type == 4: # General
                        self._draw_crown(x, y)
                        self._draw_text(str(troops[r, c]), x, y)
                    elif troops[r, c] > 0: # Normal tile with troops
                        self._draw_text(str(troops[r, c]), x, y)
                        
        pygame.display.flip()
        
        if mode == "human":
            # Handle pygame event loop to prevent OS from thinking app crashed
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
            # Control frame rate (approx 5 FPS for visualization)
            self.clock.tick(5)
            return None
        elif mode == "rgb_array":
            # Return RGB array for logging / video creation
            return np.transpose(
                pygame.surfarray.array3d(self.screen), (1, 0, 2)
            )

    def _draw_mountain(self, x, y):
        # Draw a triangle representing mountain peaks
        padding = self.cell_size * 0.15
        p1 = (x + self.cell_size / 2, y + padding)
        p2 = (x + padding, y + self.cell_size - padding)
        p3 = (x + self.cell_size - padding, y + self.cell_size - padding)
        pygame.draw.polygon(self.screen, (80, 80, 80), [p1, p2, p3])
        
    def _draw_castle(self, x, y):
        # Draw a simple castle shape outline
        padding = self.cell_size * 0.25
        w = self.cell_size - 2 * padding
        h = self.cell_size - 2 * padding
        rect = pygame.Rect(x + padding, y + padding, w, h)
        pygame.draw.rect(self.screen, (255, 255, 255), rect, 2)
        # Draw towers
        pygame.draw.line(self.screen, (255, 255, 255), (x + padding, y + padding), (x + padding, y + padding - 4), 2)
        pygame.draw.line(self.screen, (255, 255, 255), (x + padding + w, y + padding), (x + padding + w, y + padding - 4), 2)

    def _draw_crown(self, x, y):
        # Draw a simple crown outline
        padding = self.cell_size * 0.25
        cx = x + padding
        cy = y + padding
        w = self.cell_size - 2 * padding
        h = self.cell_size - 2 * padding
        
        points = [
            (cx, cy + h),
            (cx, cy),
            (cx + w * 0.25, cy + h * 0.5),
            (cx + w * 0.5, cy),
            (cx + w * 0.75, cy + h * 0.5),
            (cx + w, cy),
            (cx + w, cy + h),
        ]
        pygame.draw.polygon(self.screen, (255, 215, 0), points, 2) # Golden outline

    def _draw_text(self, text, x, y):
        text_surface = self.font.render(text, True, (255, 255, 255))
        # Center the text
        text_rect = text_surface.get_rect(center=(x + self.cell_size / 2, y + self.cell_size / 2))
        self.screen.blit(text_surface, text_rect)
        
    def _get_visibility_mask(self, grid_owners: np.ndarray, player_idx: int) -> np.ndarray:
        owned = (grid_owners == player_idx)
        visible = owned.copy()
        
        # Shift to get neighbor visibility in numpy
        # Down
        visible[1:, :] |= owned[:-1, :]
        # Up
        visible[:-1, :] |= owned[1:, :]
        # Right
        visible[:, 1:] |= owned[:, :-1]
        # Left
        visible[:, :-1] |= owned[:, 1:]
        
        return visible
        
    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
