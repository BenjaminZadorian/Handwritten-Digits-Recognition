package coursework;

import java.io.IOException;
import java.io.File;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Scanner;

public class Core {

	public static final int DATA_SET_DEPTH = 2810;
	public static final int DATA_SET_LENGTH = 64;
	
	// 2D arrays that have the first 64 data set values read into them
	public static int[][] DataSet1 = new int[DATA_SET_DEPTH][DATA_SET_LENGTH];
	public static int[][] DataSet2 = new int[DATA_SET_DEPTH][DATA_SET_LENGTH];
	
	// Arrays that hold the 65th value of each row, the target result
	public static int[] DataSet1Results = new int[DATA_SET_DEPTH];
	public static int[] DataSet2Results = new int[DATA_SET_DEPTH];
	
	public static void main(String[] args) {
		
		Dataloader loader = new Dataloader(DATA_SET_DEPTH, DATA_SET_LENGTH);
		
		try {
			loader.initDataSet(DataSet1, DataSet1Results, Dataloader.DATA_SET_FILE_PATH_1);
			loader.initDataSet(DataSet2, DataSet2Results, Dataloader.DATA_SET_FILE_PATH_2);
			System.out.println("Datasets loaded.");
			
			// Create all algorithm objects here
			// ------------------------------------------------------- Euclidean Distance -------------------------------------------------------
			AlgorithmModel EuclideanFold1 = new EuclideanDistance(DataSet1, DataSet2, DataSet1Results, DataSet2Results);
			AlgorithmModel EuclideanFold2 = new EuclideanDistance(DataSet2, DataSet1, DataSet2Results, DataSet1Results);
			 
			// ------------------------------------------------------- K-NN ---------------------------------------------------------------------
			final int K = 10;
			
			AlgorithmModel KNNFold1 = new KNN(DataSet1, DataSet2, DataSet1Results, DataSet2Results, K);
			AlgorithmModel KNNFold2 = new KNN(DataSet2, DataSet1, DataSet2Results, DataSet1Results, K);
			
			// ------------------------------------------------------- MLP ----------------------------------------------------------------------
			
			final int INPUT_SIZE = 64;
			final int HIDDEN_SIZE = 64;
			final int LAYER_COUNT = 3;
			final double LEARNING_RATE = 0.005;
			final int EPOCHS = 500;
			
			AlgorithmModel MLPFold1 = new MLP(INPUT_SIZE, HIDDEN_SIZE, LAYER_COUNT, LEARNING_RATE, EPOCHS, DataSet1, DataSet2, DataSet1Results, DataSet2Results);
			AlgorithmModel MLPFold2 = new MLP(INPUT_SIZE, HIDDEN_SIZE, LAYER_COUNT, LEARNING_RATE, EPOCHS, DataSet2, DataSet1, DataSet2Results, DataSet1Results);

			// ------------------------------------------------------- Print Statements ---------------------------------------------------------
			
			System.out.println("Euclidean Distance 2 Fold Accuracy: " + TwoFoldAccuracy(EuclideanFold1, EuclideanFold2));
			System.out.println("----------------------------------------------------");
			System.out.println("KNN 2 Fold Accuracy: " + TwoFoldAccuracy(KNNFold1, KNNFold2));
			System.out.println("----------------------------------------------------");
			System.out.println("MLP 2 Fold Accuracy: " + TwoFoldAccuracy(MLPFold1, MLPFold2));
			System.out.println("----------------------------------------------------");
			
		} catch (IOException error) {
			// throw error if the files cannot be found
			System.err.println("Error: Loading data failed: " + error.getMessage());
		}		
	}
	
	public static double TwoFoldAccuracy(AlgorithmModel m1, AlgorithmModel m2) {
		return (m1.GetTimedAccuracy(DATA_SET_DEPTH) + m2.GetTimedAccuracy(DATA_SET_DEPTH)) / 2.0;
	}	
}
