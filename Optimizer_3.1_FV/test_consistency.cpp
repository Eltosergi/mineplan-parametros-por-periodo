// =====================================================================================
// test_consistency.cpp
// Arnés de prueba (NO forma parte del entregable de producción).
//
// Verifica que la contabilidad incremental del nuevo ProcessingOptimizer sea
// consistente: aplica una secuencia de movimientos Shift/Exchange usando Test() +
// actualización de conjuntos + Execute() (exactamente como hace Optimization), y al
// final compara el NPV mantenido incrementalmente contra una recomputación completa
// desde cero (InitializeGlobalProcessingState).
// =====================================================================================
#include <iostream>
#include <random>
#include <cmath>
#include "DataStructures.hpp"
#include "LoadAndSaveData.hpp"
#include "ProcessingOptimizer.hpp"

int main(int argc, char** argv){
	if (argc < 2){ std::cout << "usage: test_consistency <configuration.txt>" << std::endl; return 1; }

	DataStructures Data;
	LoadAndSaveData DataLoaded = LoadAndSaveData(&Data);
	DataLoaded.LoadConfiguration(argv[1]);
	DataLoaded.LoadOreBody();
	Data.Initializing();
	DataLoaded.Validation();

	ProcessingOptimizer Optimizer(&Data);
	Optimizer.InitializeGlobalProcessingState();

	const int NumberOfPeriods = stoi((*Data.GetConfiguration())["NumberOfPeriods"]);
	std::mt19937 rng(12345);

	auto applyShift = [&](int CurrentPeriod, MineBlock* Block, int TargetPeriod){
		MineBlockSet To; To.insert(Block);
		MineBlockSet From;
		double TestResult = Optimizer.Test(CurrentPeriod, To, TargetPeriod, From);
		// Actualización de conjuntos y costo minero, igual que ExecuteShiftBefore/After
		(*Data.GetBlocksInPeriod())[CurrentPeriod].erase(Block);
		(*Data.GetBlocksInPeriod())[TargetPeriod].insert(Block);
		(*Data.GetExtractionPeriodOfBlock())[Block] = TargetPeriod;
		*Data.GetExpectedMiningCost() += Block->ExpectedCostOfMiningBlockInPeriod[TargetPeriod]
					       - Block->ExpectedCostOfMiningBlockInPeriod[CurrentPeriod];
		Optimizer.Execute(CurrentPeriod, To, TargetPeriod, From);
		*Data.GetNPV() = TestResult;
	};

	auto applyExchange = [&](int PeriodB, MineBlock* B, int PeriodBP, MineBlock* BP){
		MineBlockSet To; To.insert(B);	// B va al PeriodBP
		MineBlockSet From; From.insert(BP);	// BP va al PeriodB
		double TestResult = Optimizer.Test(PeriodB, To, PeriodBP, From);
		(*Data.GetBlocksInPeriod())[PeriodB].erase(B);
		(*Data.GetBlocksInPeriod())[PeriodBP].insert(B);
		(*Data.GetBlocksInPeriod())[PeriodBP].erase(BP);
		(*Data.GetBlocksInPeriod())[PeriodB].insert(BP);
		(*Data.GetExtractionPeriodOfBlock())[B] = PeriodBP;
		(*Data.GetExtractionPeriodOfBlock())[BP] = PeriodB;
		*Data.GetExpectedMiningCost() += B->ExpectedCostOfMiningBlockInPeriod[PeriodBP]
					       - B->ExpectedCostOfMiningBlockInPeriod[PeriodB]
					       + BP->ExpectedCostOfMiningBlockInPeriod[PeriodB]
					       - BP->ExpectedCostOfMiningBlockInPeriod[PeriodBP];
		Optimizer.Execute(PeriodB, To, PeriodBP, From);
		*Data.GetNPV() = TestResult;
	};

	auto randomBlockOf = [&](int Period) -> MineBlock* {
		MineBlockSet& Set = (*Data.GetBlocksInPeriod())[Period];
		if (Set.empty()) return nullptr;
		std::uniform_int_distribution<size_t> dist(0, Set.size() - 1);
		size_t k = dist(rng);
		MineBlockSet::iterator it = Set.begin();
		std::advance(it, k);
		return *it;
	};

	// 1) Ingesta: 400 shifts desde el período ficticio hacia períodos reales aleatorios.
	for (int i = 0; i < 400; ++i){
		MineBlock* Block = randomBlockOf(NumberOfPeriods);
		if (Block == nullptr) break;
		std::uniform_int_distribution<int> dist(0, NumberOfPeriods - 1);
		applyShift(NumberOfPeriods, Block, dist(rng));
	}
	// 2) 200 shifts entre períodos reales adyacentes.
	for (int i = 0; i < 200; ++i){
		std::uniform_int_distribution<int> dist(0, NumberOfPeriods - 1);
		int P = dist(rng);
		int Q = (P + 1 <= NumberOfPeriods - 1) ? P + 1 : P - 1;
		MineBlock* Block = randomBlockOf(P);
		if (Block == nullptr) continue;
		applyShift(P, Block, Q);
	}
	// 3) 200 exchanges entre pares de períodos reales distintos.
	for (int i = 0; i < 200; ++i){
		std::uniform_int_distribution<int> dist(0, NumberOfPeriods - 1);
		int P = dist(rng), Q = dist(rng);
		if (P == Q) continue;
		MineBlock* B = randomBlockOf(P);
		MineBlock* BP = randomBlockOf(Q);
		if (B == nullptr || BP == nullptr) continue;
		applyExchange(P, B, Q, BP);
	}

	double BookkeptNPV = *Data.GetNPV();
	double BookkeptGONPV = *Data.GetGlobalOptimizedNPV();
	std::vector <double> BookkeptGVEP = *Data.GetGlobalValueEachPeriod();

	// Recomputación completa desde cero con una instancia nueva.
	ProcessingOptimizer FreshOptimizer(&Data);
	FreshOptimizer.InitializeGlobalProcessingState();

	double RecomputedNPV = *Data.GetNPV();
	double RecomputedGONPV = *Data.GetGlobalOptimizedNPV();

	std::cout << "============================================================" << std::endl;
	std::cout << "Bookkept   NPV: " << std::to_string(BookkeptNPV)
		  << "  GlobalOptimizedNPV: " << std::to_string(BookkeptGONPV) << std::endl;
	std::cout << "Recomputed NPV: " << std::to_string(RecomputedNPV)
		  << "  GlobalOptimizedNPV: " << std::to_string(RecomputedGONPV) << std::endl;

	bool OK = true;
	double Scale = std::max(1.0, std::abs(RecomputedNPV));
	if (std::abs(BookkeptNPV - RecomputedNPV) / Scale > 1e-9) OK = false;
	if (std::abs(BookkeptGONPV - RecomputedGONPV) / std::max(1.0, std::abs(RecomputedGONPV)) > 1e-9) OK = false;
	for (int P = 0; P <= NumberOfPeriods; ++P){
		if (std::abs(BookkeptGVEP[P] - (*Data.GetGlobalValueEachPeriod())[P]) /
		    std::max(1.0, std::abs((*Data.GetGlobalValueEachPeriod())[P])) > 1e-9){
			std::cout << "MISMATCH in GlobalValueEachPeriod[" << P << "]: "
				  << std::to_string(BookkeptGVEP[P]) << " vs "
				  << std::to_string((*Data.GetGlobalValueEachPeriod())[P]) << std::endl;
			OK = false;
		}
	}
	std::cout << (OK ? "CONSISTENCY TEST PASSED" : "CONSISTENCY TEST FAILED") << std::endl;
	return OK ? 0 : 2;
}
