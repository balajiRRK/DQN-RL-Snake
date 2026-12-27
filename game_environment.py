import pygame
import sys
import random
import numpy as np

pygame.init()

# Game Environment Interface for RL
class SnakeEnv:
    def __init__(self, screen_width=400, screen_height=400, block_size=20, starting_size=3, headless=False):
        self.SCREEN_WIDTH = screen_width
        self.SCREEN_HEIGHT = screen_height
        self.BLOCK_SIZE = block_size
        self.STARTING_SIZE = starting_size

        self.grid_width = self.SCREEN_WIDTH // self.BLOCK_SIZE
        self.grid_height = self.SCREEN_HEIGHT // self.BLOCK_SIZE

        if headless:
            self.window = pygame.Surface((self.SCREEN_WIDTH, self.SCREEN_HEIGHT))   # off-screen, no OS window
        else:
            self.window = pygame.display.set_mode((self.SCREEN_WIDTH, self.SCREEN_HEIGHT))
        self.font = pygame.font.SysFont('Arial', 15, bold=False)
        self.clock = pygame.time.Clock()
        H, W = self.grid_height, self.grid_width
        self._wall = np.pad(np.zeros((H, W), np.float32),
                            ((H-1, H-1), (W-1, W-1)), constant_values=1.0)
        self.reset()

    def reset(self):
        self.snake_alive = True
        self.snake_size = self.STARTING_SIZE
        self.initial_x = 100
        self.initial_y = 100
        self.snake_body = [(self.initial_x, self.initial_y), (self.initial_x-self.BLOCK_SIZE, self.initial_y), (self.initial_x-(self.BLOCK_SIZE * 2), self.initial_y)]
        self.snake_dir = (1, 0)
        self.next_dir = self.snake_dir
        self.randomize_food()

        return self.get_observation()

    def get_observation(self):
        H, W, B = self.grid_height, self.grid_width, self.BLOCK_SIZE
        body = np.zeros((H, W), np.float32)
        food = np.zeros((H, W), np.float32)

        n = len(self.snake_body)
        for i, (x, y) in enumerate(self.snake_body[1:], start=1):
            body[y // B, x // B] = (n - i) / n          # age: tail ≈ 0, neck ≈ 1
        if self.food is not None:
            food[self.food[1] // B, self.food[0] // B] = 1.0

        hx, hy = self.snake_body[0][0] // B, self.snake_body[0][1] // B

        # pad so the head sits exactly at the centre of a (2H-1, 2W-1) canvas
        pad = ((H - 1, H - 1), (W - 1, W - 1))
        body = np.pad(body, pad)
        food = np.pad(food, pad)

        sl = (slice(hy, hy + 2 * H - 1), slice(hx, hx + 2 * W - 1))
        obs = np.stack([body[sl], food[sl], self._wall[sl]])   # (3, 39, 39), head at centre

        # rotate so the snake's heading points up
        k = {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}[self.snake_dir]
        return np.ascontiguousarray(np.rot90(obs, k, axes=(1, 2)))

    def step(self, action):

        reward = -0.01

        dx, dy = self.snake_dir 
        if action == 0: # turn left
            self.snake_dir = (dy, -dx)
        elif action == 2:
            self.snake_dir = (-dy, dx)
        # else action == 1: # go straight, no change

        (dx, dy) = self.snake_dir
        old_x, old_y = self.snake_body[0]
        new_head = (old_x + dx * self.BLOCK_SIZE, old_y + dy * self.BLOCK_SIZE)

        done = False
        x, y = new_head
        if x < 0 or x >= self.SCREEN_WIDTH or y < 0 or y >= self.SCREEN_HEIGHT:
            self.snake_alive = False
            reward -= 1
            done = True
 
        # check if new head collisions with body before insertion
        elif new_head in self.snake_body[:-1]: # check all but last tail segment so that snake can chase tail without dying
            self.snake_alive = False
            reward -= 1
            done = True
        else:
            self.snake_body.insert(0, new_head)

            if new_head == self.food:
                self.snake_size += 1
                reward += 1
                if not self.randomize_food():
                    done = True
            else:
                if len(self.snake_body) > self.snake_size:
                    self.snake_body.pop()

        obs = self.get_observation()

        return obs, reward, done

    def randomize_food(self):
        occupied = set(self.snake_body)
        free = [(x, y)
                for x in range(0, self.SCREEN_WIDTH, self.BLOCK_SIZE)
                for y in range(0, self.SCREEN_HEIGHT, self.BLOCK_SIZE)
                if (x, y) not in occupied]
        if not free:            # board completely full
            self.food = None
            return False
        self.food = random.choice(free)
        return True

    def draw_snake(self):
        for i, segment in enumerate(self.snake_body):

            max_green = 255
            min_green = 90 # not fully dark so doesnt blend in with black background
            green_fade = int(max_green - (i / len(self.snake_body)) * (max_green - min_green))
            color = (0, green_fade, 0)

            (x, y) = segment
            rect = pygame.Rect(x, y, self.BLOCK_SIZE, self.BLOCK_SIZE)

            pygame.draw.rect(self.window, color, rect)

    def draw_food(self):
        if self.food is None:
            return

        x, y = self.food
        rect = pygame.Rect(x, y, self.BLOCK_SIZE, self.BLOCK_SIZE)
        
        pygame.draw.rect(self.window, (255, 0, 0), rect)

    def move_snake(self):

        (dx, dy) = self.snake_dir
        (x, y) = self.snake_body[0] # head coords
        new_head = (x + (dx * self.BLOCK_SIZE), y + (dy * self.BLOCK_SIZE))

        # wall collision detection
        x, y = new_head
        if x < 0 or x >= self.SCREEN_WIDTH or y < 0 or y >= self.SCREEN_HEIGHT:
            self.snake_alive = False

        # check if new head collisions with body before insertion
        if new_head in self.snake_body[:-1]: # check all but last tail segment so that snake can chase tail without dying
            self.snake_alive = False

        self.snake_body.insert(0, new_head)

        # eats fruit
        if new_head == self.food:
            self.snake_size += 1
            if not self.randomize_food():
                self.snake_alive = False
 
        if len(self.snake_body) > self.snake_size:
            self.snake_body.pop()

    def display_score(self):
        self.window.blit(self.font.render("Score: " + str(self.snake_size - self.STARTING_SIZE), True, 'white'), (0, 0))

# ------- MANUAL Snake -------

# only execute if game_env file was executed, not if the file is imported
if __name__ == "__main__": 
        
    env = SnakeEnv()

    # allows fps to be high while limiting game tickspeed
    GAME_TICK = pygame.USEREVENT
    pygame.time.set_timer(GAME_TICK, 150) # 150ms default

    # Main Game Loop
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if env.snake_alive:

                # update dir not move snake on keypress since movement should be gated by game tickspeed while keypress handle should be handled constantly (at a 60fps rate)
                # updates next_dir and not snake_dir since user can queue multiple movement commands during 1 game tick which shouldn't be allowed
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RIGHT and env.snake_dir != (-1, 0):
                        env.next_dir = (1, 0)
                    elif event.key == pygame.K_LEFT and env.snake_dir != (1, 0):
                        env.next_dir = (-1, 0)
                    elif event.key == pygame.K_UP and env.snake_dir != (0, 1):
                        env.next_dir = (0, -1)
                    elif event.key == pygame.K_DOWN and env.snake_dir != (0, -1):
                        env.next_dir = (0, 1)

                if event.type == GAME_TICK:
                    env.snake_dir = env.next_dir
                    env.window.fill('black')
                    env.draw_snake()
                    env.draw_food()
                    env.move_snake()
                    env.display_score()
            else:
                env.window.blit(env.font.render("Dead", True, 'red'), (env.SCREEN_WIDTH // 2 - 30, env.SCREEN_HEIGHT // 2))

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        env.reset()
            
        pygame.display.flip()
        env.clock.tick(60)
