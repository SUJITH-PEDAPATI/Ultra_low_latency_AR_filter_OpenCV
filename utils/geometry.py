## Importing libraries
import math

def distance(point1,point2):
    distanceX = point2[0] - point1[0]
    distanceY = point2[1] - point2[1]
    return math.sqrt(pow(distanceX,2)+pow(distanceY,2))

def midpoint(point1,point2):
    return ((point2[0] + point1[0])/2,(point2[1] + point2[1])/2)
