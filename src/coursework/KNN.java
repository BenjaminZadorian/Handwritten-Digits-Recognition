package coursework;

//------------------------------ K-NN Algorithm ------------------------------

public class KNN implements AlgorithmModel {

	private int K;
	
	private int[][] testSet;
	private int[][] trainingSet;
	
	private int[] testSetResults;
	private int[] trainingSetResults;
	
	public KNN(int[][] testSet, int[][] trainingSet, int[] testSetResults, int[] trainingSetResults, int k) {
		this.testSet = testSet;
		this.trainingSet = trainingSet;
		this.testSetResults = testSetResults;
		this.trainingSetResults = trainingSetResults;
		this.K = k;
	}
	
	private double CalculateDistance(int[] testSet, int[] trainingSet) {
		double sum = 0;
		for (int i = 0; i < testSet.length; i++) {
			double difference = testSet[i] - trainingSet[i];
			sum += difference * difference;
		}
		
		return Math.sqrt(sum);
	}	
	
	// find the most common distance result from the K-NN
	private int MostCommonResult(int[] bestDistancesIndex) {
		
		int[] counting = new int[10];
		
		for (int i = 0; i < bestDistancesIndex.length; i++) {
			int index = bestDistancesIndex[i];
			int result = trainingSetResults[index];
			counting[result]++;
		}
		
		int mostCommonCount = -1;
		int mostCommonResult = -1;
		
		for (int result = 0; result < counting.length; result++) {
			if (counting[result] > mostCommonCount) {
				mostCommonCount = counting[result];
				mostCommonResult = result;
			}
		}
		
		return mostCommonResult;
	}
	
	// similar to EuclideanDistance NearestNeighbor function but instead holds an array of values that are compared each loop
	private double NearestNeighbors(int dataSetDepth) {
		int correct = 0;
		
		for (int testIterator = 0; testIterator < dataSetDepth; testIterator++) {
			 // array that will hold all the of the K closest values
			double[] bestDistances = new double[K];
			 // array to hold the indexs of the closest values
			int[] bestDistancesIndex = new int[K];
			for (int i = 0; i < K; i++) {
			    bestDistancesIndex[i] = -1;
			}
			
			// Set the bestDistances array to be the largest possible positive amount
			for (int i = 0; i < K; i++) {
			    bestDistances[i] = Double.POSITIVE_INFINITY;
			}
			
			for (int trainingIterator = 0; trainingIterator < dataSetDepth; trainingIterator++) {
				double currentDistance = CalculateDistance(testSet[testIterator], trainingSet[trainingIterator]);
				
				// Init as negative infinity so that it starts the seearch with the lowerst possible number
				double largestDistance = Double.NEGATIVE_INFINITY;
				int largestDistanceIndex = 0;
				
				// find the largest distance in the bestDistances array
				for (int largestIterator = 0; largestIterator < K; largestIterator++) {
					if (bestDistances[largestIterator] > largestDistance) {
						largestDistance = bestDistances[largestIterator];
						largestDistanceIndex = largestIterator;
					}
				}
				
				// compare the currentDistance to only the largest Distance
				if (currentDistance < largestDistance) {
					bestDistances[largestDistanceIndex] = currentDistance;
					bestDistancesIndex[largestDistanceIndex] = trainingIterator;
				}
			}
			
			int predicted = MostCommonResult(bestDistancesIndex);
			int actual = testSetResults[testIterator];
			
			if (predicted == actual) {
				correct++;
			}
		}
		
		System.out.println("Result: " + correct + "/" + dataSetDepth);
		
		return (correct * 100.0) / dataSetDepth;
		
	}
	
	@Override
	public double GetTwoFoldAccuracy(int dataSetDepth) {
		System.out.println("Running K-NN");
		System.out.println("-------------------");
		return NearestNeighbors(dataSetDepth);
	}
}
