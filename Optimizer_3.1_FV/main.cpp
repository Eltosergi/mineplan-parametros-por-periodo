#include <iostream>
#include <stdexcept>
#include <string>
#include <set>
#include <ctime>
#include "DataStructures.hpp"
#include "LoadAndSaveData.hpp"
#include "ProcessingOptimizer.hpp"
#include "Optimization.hpp"

int main (int argc, char**argv) {
	std::cout << "#################################################" << std::endl;
	std::cout << "##                                             ##" << std::endl;
	std::cout << "##           MINE PLANNING SIMULATOR           ##" << std::endl;
	std::cout << "##           Author: Aldo Quelopana            ##" << std::endl;
	std::cout << "##         Email: aldo.quelopana@ucn.cl        ##" << std::endl;
	std::cout << "##  Matheuristic version: N rocks / M modes /  ##" << std::endl;
	std::cout << "##               K metals (2026)               ##" << std::endl;
	std::cout << "##                                             ##" << std::endl;
	std::cout << "#################################################" << std::endl;
	if (argv[1] == NULL){
		std::cout << "Abort: Configuration file missing. Try again..." << std::endl;
		std::cout << "For example ./simulator.out configuration.txt" <<std::endl;
		return (0);
	}

	time_t Beginning, EndInitialSolution, End;
	time(&Beginning);

	DataStructures Data = DataStructures();

	try {

	LoadAndSaveData Files = LoadAndSaveData(&Data);
	Files.LoadConfiguration(argv[1]);
	Files.LoadOreBody();
	Data.Initializing();

	Files.Validation();

	ProcessingOptimizer OptimizerInstance = ProcessingOptimizer(&Data);

	// Inicializa el estado global de la optimización del procesamiento a partir de la
	// solución inicial vigente (vacía o cargada con WarmStart): conteo de tipos de roca
	// por período/escenario, modos ejecutables, GlobalValueEachPeriod, GlobalOptimizedNPV
	// y el NPV total de la solución inicial.
	OptimizerInstance.InitializeGlobalProcessingState();

	Optimization OptimatedSolution = Optimization(&Data, &OptimizerInstance);
	OptimatedSolution.GetOptimizedSolution();

	Files.SaveMinePlan();
	OptimizerInstance.SavePeriodReport("sensor/period_results.csv");
	// The following code is for correcting the deviations generated during the optimization
	
	time(&End);

	std::cout << "Optimized Solution NPV: " + std::to_string(*Data.GetNPV()) << std::endl;
	std::cout << "Computation Time: " << difftime (End, Beginning) << " s" << std::endl;
	//std::cout << "Computation Time - Copy: " << *Data.GetTotalDurationCopy() << " [s]." << std::endl;
	//std::cout << "Computation Time - DW: " << *Data.GetTotalDurationDW() << " [s]." << std::endl;
	//std::cout << "Computation Time - SM: " << *Data.GetTotalDurationSM() << " [s]." << std::endl;

	} catch (const std::exception& error) {
		std::cerr << "ERROR: " << error.what() << std::endl;
		return 1;
	}
	return (0);
}
