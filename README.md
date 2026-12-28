# Deep Reinforcement Learning Snake Game AI

This project implements a Deep Q-Network with a Convolutional Neural Network to learn and play the classic Snake game. Built with PyTorch and Pygame, the agent learns through interaction with the Snake game environment through repetitive play where it fine-tunes its policy to achieve better results. The training process includes model check-pointing, gameplay recording, epsilon-greedy exploration, logging key metrics and performance visualization with rolling averages of score and loss.

There are two pre-trained model files included: `best_model.pth`, which contains only the trained model weights and `training_checkpoint.pth`, which includes the model weights along with additional training data to allow you to resume training. Both were trained using my local RTX 5060 for ~7 hours over 20,000 episodes, achieving a peak average score of ~50 and a peak single-run score of 98 during training.

After training the model, I ran inference on it to benchmark its full capabilities on test mode and over 500 episodes for 20 minutes it achieved an average score of 54 across all episodes and a peak single-run score of 94 during testing. 

Below is a visualization of key metrics logged during training that the program creates once the training is completed:
<img width="1000" height="800" alt="20k_eps_egocentric" src="https://github.com/user-attachments/assets/263e11eb-dcbd-4270-9c15-4a5b79da9a2e" />


## Installation

1. Install dependencies:
```
pip install -r requirements.txt
```

## Usage

To train a new model:
```
python snake_agent.py train
```

To continue training a saved model:
```
python snake_agent.py train <model_weights_filename>.pth
```

To test a saved model:
```
python snake_agent.py test <model_weights_filename>.pth
```

Additionally, you can also modify the hyperparameters or constants in `snake_agent.py` file such as RENDER_EVERY to either speed up training by reducing the frequency of rendering being done or you can slow down training but improve visualization potentially for debugging purposes by increasing the frequency of rendering. 

## Demo

https://github.com/user-attachments/assets/aef687ce-233b-4ff8-9045-671547d9ae48


