# Kaggriculture - Advanced Farmers
General Rule: simple and concise presentation style. Use images and diagrams to explain as much as possible. Avoid wordy screen and small fonts
## Title page
Title:Kaggriculture - Advanced Farmers - Final Project Presentation
Name: Key Tran, Connor Tran, Jean Guo, Kavya Bharadwaj​
Today's date

## Introduction
Imagine you are managing a farm ![farm image](frontend/assets/Other_Images/Farm.jpg), you are balancing ![planting](frontend/assets/Other_Images/Planting.jpg), Animal care![Aanimal care1](frontend/assets/Other_Images/AnimalCare.jpg)![Aanimal care2](frontend/assets/Other_Images/AnimalCare2.jpg), harvesting ![veggie](frontend/assets/Other_Images/Harvesting Crop.PNG) ![milk](frontend/assets/Other_Images/HarvestingMilk.PNG) and processing goods for added value ![cheese](frontend/assets/Other_Images/ProcessingRawProducts.jpg) ![wine](frontend/assets/Other_Images/HighYield.jpg).

How do we maximize profit with limited space and time?

## Problem Definition
Kaggriculture is a simplified simulated farm environment to train an agent to learn complex farming behavior
Supported behavior categories: moving, crop planting, animal care, buy/ sell
*Show Kaggriculture interface here ![Kagg](frontend/assets/Other_Images/Kaggriculture_interface.png)
Goal: maximize profit in a 24h x 30day operation window

Note: animate this part with simple diagrams.
agent -> (current states, behaviors) -> Revenue at the end of day 30 (reward)

## Challenges

### Complex Interdependent Behavior
- plant wheat -> feed animals
- farmer navigation
#### Solution
Action Masking, Behavior Clone

### Fluctuating Marketing Behavior
- quantity of the items sold impact item price
- Shops pop up at random
#### Solution
Multi-expert BC, Self play loop

## Midpoint Recap: Lone carrot farmer (v2.1)
create a simple workflow based on !(frontend/assets/Other_Images/carrot_farmer.png)
Very briefly Explain Proximal Policy Optimization (PPO) graphically
note: in Cloning block, add 'carrot farming on starting square'. then draw a self loop for PPO league block
### Results and Issues
The approach works in general, however it has a few issues:
1. limited experiment from starter: starter bot only know how to grow carrots
    Improvement: better starting expert
2. No exploration:only learned growing carrots
    Improvement: adaptive entropy to Preventing Entropy Collapse and Balancing Exploration and Exploitation
Insert kaggle submission here

## Improved Approach: Multi-expert BC + Self Play PPO
use a similar work flow from v2.1, but change the carrot farming part in the Cloning block to the new improved expert agent
### Expert Agents
Dedicate one to two slide/page for each expert agent in folder 'frontend/heuristic_agent_summary'

## Results
show v2.7 run parameters, run results replay, training epoch history

## Other approaches
Create a chart comparing all versions (v2.1 - v2.7, v3, v4) with following column:
| version | Expert Agents |Baseline $| Best $ | Issues |
Note:
- for the current best run: v2.5 $8,739 greedy and $8,458 sampled, compared to the Key self-play baseline of $8,319.
- v2.3 baseline $38085, best $13851
- If no Best $, leave it as NA
- Use behavior_clone_RL/V2_VERSIONS_COMPARISON.md, behavior_clone_RL/kaggriculture_RL_v3.ipynb, behavior_clone_RL/kaggriculture_RL_v4.ipynb for information

### What we have learned
- Having good starting agents is very effective
- Less is more
- Other...






