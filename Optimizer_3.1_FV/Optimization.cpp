#include "Optimization.hpp"
#include "ProcessingOptimizer.hpp"
#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <string>

// thread_local: cada hilo de OpenMP obtiene su propia instancia de
// ProcessingOptimizer sin necesidad de #include <omp.h> ni
// omp_get_thread_num().
static thread_local ProcessingOptimizer *threadLocalOpt = nullptr;
static thread_local DataStructures *threadLocalData = nullptr;

Optimization::Optimization(DataStructures *data,
                           ProcessingOptimizer *processingOptimizerInstance) {
  this->Data = data;
  this->ProcessingOptimizerInstance = processingOptimizerInstance;
}

void Optimization::GetOptimizedSolution(bool isRerun) {

  std::cout << "->Optimizing the solution....." << std::endl;

  // Reset contadores de instrumentación para cada corrida
  std::chrono::time_point<std::chrono::high_resolution_clock> Inicio, Termino;
  double CandidateObjectiveValue, TestObjectiveValue;
  int PassesWithoutImprovement = 0, MaximumPassesWithoutImprovement = 3;

  int numPeriods =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));

  int tries = 0;

  bool SolutionHasImproved, SolutionHasImprovedInCurrentNeighbourhood;
  bool VisitNeighbourhood1 = true, VisitNeighbourhood2 = true,
       VisitNeighbourhood3 = true;
  std::vector<bool> VisitPeriodInNeighbourhood1(
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) + 1,
      true),
      VisitPeriodInNeighbourhood2(
          stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) + 1,
          true),
      VisitPeriodInNeighbourhood3(
          stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) + 1,
          true);

  std::forward_list<MineBlock *> PostponableMineBlockList,
      ExpeditableMineBlockList;
  MineBlock *CandidateBlock, *CandidateBlock2;

  // thread_local se encarga de crear un ProcessingOptimizer por hilo.
  // El número de hilos se controla externamente con OMP_NUM_THREADS.

  do {
    SolutionHasImproved = false;
    // Exchange
    if (VisitNeighbourhood1) {
      std::cout << "  ->Entering Exchange Neighbourhood....." << std::endl;
      VisitNeighbourhood1 = false;
      Inicio = std::chrono::high_resolution_clock::now();

      int exchangePass = 0;
      do { // Beging of the While (SolutionHasImprovedInCurrentNeighbourhood)
        exchangePass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;

        // In this case the range is until 'NumberOfPeriod - 1', because we are
        // optimizing the solution; we don't considered the time beyond.
        for (int PeriodIndex = 0;
             PeriodIndex <
             stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
             PeriodIndex++) {

          if (VisitPeriodInNeighbourhood1[PeriodIndex]) {
            std::cout << "Exchange -> Period: " + std::to_string(PeriodIndex)
                      << std::endl;
            // Inicio = std::chrono::high_resolution_clock::now();
            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();
            this->MakePostponableMineBlockList(PeriodIndex,
                                               PostponableMineBlockList);
            this->MakeExpeditableMineBlockList(PeriodIndex + 1,
                                               ExpeditableMineBlockList);

            std::vector<MineBlock *> postBlocks(
                PostponableMineBlockList.begin(),
                PostponableMineBlockList.end());
            std::vector<MineBlock *> expBlocks(ExpeditableMineBlockList.begin(),
                                               ExpeditableMineBlockList.end());

            // Instrumentación Exchange

            for (size_t i = 0; i < postBlocks.size(); i++) {
              MineBlock *b1 = postBlocks[i];

              std::vector<double> objResults(
                  expBlocks.size(), -std::numeric_limits<double>::infinity());

#pragma omp parallel for schedule(dynamic)
              for (int j = 0; j < (int)expBlocks.size(); j++) {
                // thread_local: cada hilo crea su ProcessingOptimizer una sola
                // vez
                if (!threadLocalOpt || threadLocalData != this->Data) {
                  delete threadLocalOpt;
                  threadLocalOpt = new ProcessingOptimizer(this->Data);
                  threadLocalData = this->Data;
                }
                MineBlock *b2 = expBlocks[j];
                objResults[j] = this->TestExchange(
                    (*(*this->Data)
                          .GetOreBody())[b1->XIndex][b1->YIndex][b1->ZIndex],
                    (*(*this->Data)
                          .GetOreBody())[b2->XIndex][b2->YIndex][b2->ZIndex],
                    *threadLocalOpt);
              }

              for (int j = 0; j < (int)expBlocks.size(); j++) {
                if (std::isfinite(objResults[j]) &&
                    objResults[j] >= CandidateObjectiveValue) {
                  CandidateObjectiveValue = objResults[j];
                  CandidateBlock = b1;
                  CandidateBlock2 = expBlocks[j];
                }
              }
            } // End postBlocks loop

            if (CandidateObjectiveValue >= (*(*this->Data).GetNPV())) {
              if ((CandidateObjectiveValue - (*(*this->Data).GetNPV())) >
                  std::max(1.0, std::abs(*Data->GetNPV() +
                                         Data->DiscountedInvestment())) *
                      0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                std::cout << "Valor Despues: " +
                                 std::to_string(CandidateObjectiveValue)
                          << std::endl;
                (*(*this->Data).GetNPV()) = CandidateObjectiveValue;
              }

              this->ExecuteExchange(*CandidateBlock, *CandidateBlock2);
              VisitNeighbourhood2 = true;
              VisitNeighbourhood3 = true;
              if (PeriodIndex > 0) {
                VisitPeriodInNeighbourhood1[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;
            } else {
              VisitPeriodInNeighbourhood1[PeriodIndex] = false;
            }
          } // End if (VisitPeriod)
          Termino = std::chrono::high_resolution_clock::now();
          // std::cout << "    Period Time: " <<
          // std::chrono::duration<double>(Termino - Inicio).count() << " s" <<
          // std::endl;
        } // End For PeriodIndex
      } while (SolutionHasImprovedInCurrentNeighbourhood);
      Termino = std::chrono::high_resolution_clock::now();

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: "
                << std::chrono::duration<double>(Termino - Inicio).count()
                << " s." << std::endl;
    } // End of the If (VisitNeighbourhood1)

    // Shift-After
    if (VisitNeighbourhood2) {
      std::cout << "  ->Entering Shift-After Neighbourhood....." << std::endl;
      VisitNeighbourhood2 = false;
      Inicio = std::chrono::high_resolution_clock::now();

      int shiftAfterPass = 0;
      do { // Begin of the While (SolutionHasImprovedInCurrentNeighbourhood)
        shiftAfterPass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;
        double TestObjectiveValue;
        // double TestObjectiveValueThread;
        MineBlock *PreCandidateBlock;
        // MineBlock* PreCandidateBlockThread;

        for (int PeriodIndex = stoi((*(*this->Data).GetConfiguration())
                                        .at("NumberOfPeriods")) -
                               1;
             PeriodIndex >= 0; PeriodIndex--) {

          if (VisitPeriodInNeighbourhood2[PeriodIndex]) {
            std::cout << "Shift-After -> Period: " + std::to_string(PeriodIndex)
                      << std::endl;

            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();

            std::vector<MineBlock *> blocks(
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].begin(),
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].end());

            std::vector<double> objResults(
                blocks.size(), -std::numeric_limits<double>::infinity());

#pragma omp parallel for schedule(dynamic)
            for (int idx = 0; idx < (int)blocks.size(); idx++) {
              if (!threadLocalOpt || threadLocalData != this->Data) {
                delete threadLocalOpt;
                threadLocalOpt = new ProcessingOptimizer(this->Data);
                threadLocalData = this->Data;
              }
              objResults[idx] = this->TestShiftAfter(
                  (*(*this->Data)
                        .GetOreBody())[blocks[idx]->XIndex][blocks[idx]->YIndex]
                                      [blocks[idx]->ZIndex],
                  *threadLocalOpt);
            }

            for (int idx = 0; idx < (int)blocks.size(); idx++) {
              if (std::isfinite(objResults[idx]) &&
                  objResults[idx] >= CandidateObjectiveValue) {
                CandidateObjectiveValue = objResults[idx];
                CandidateBlock = blocks[idx];
              }
            }

            if (CandidateObjectiveValue >= (*((*this->Data).GetNPV()))) {
              if ((CandidateObjectiveValue - (*((*this->Data).GetNPV()))) >
                  std::max(1.0, std::abs(*Data->GetNPV() +
                                         Data->DiscountedInvestment())) *
                      0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                (*((*this->Data).GetNPV())) = CandidateObjectiveValue;
                std::cout << "Valor Despues: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
              }

              this->ExecuteShiftAfter(*CandidateBlock);
              VisitNeighbourhood1 = true;
              VisitNeighbourhood3 = true;
              if (PeriodIndex > 0) {
                VisitPeriodInNeighbourhood1[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;

            } else {
              VisitPeriodInNeighbourhood2[PeriodIndex] = false;
            }
          } // Enf If (VisitPeriodIn Neighbourhood2[periodIndex])
          // std::cout << "Llega "  + std::to_string(PeriodIndex)<< std::endl;
        } // End For PeriodIndex

      } while (SolutionHasImprovedInCurrentNeighbourhood);
      Termino = std::chrono::high_resolution_clock::now();

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: "
                << std::chrono::duration<double>(Termino - Inicio).count()
                << " s." << std::endl;
      // std::cout << "    OK" << std::endl;
    } // End of the If (VisitNeighbourhood2)

    // Shift-Before
    if (VisitNeighbourhood3) {
      std::cout << "  ->Entering Shift-Before Neighbourhood....." << std::endl;
      VisitNeighbourhood3 = false;
      Inicio = std::chrono::high_resolution_clock::now();

      int shiftBeforePass = 0;
      do { // Begin of While (SolutionHasImprovedInCurrentNeighbourhood)
        shiftBeforePass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;
        double TestObjectiveValue;
        // double TestObjectiveValueThread;
        MineBlock *PreCandidateBlock;
        // MineBlock* PreCandidateBlockThread;

        for (int PeriodIndex = 1;
             PeriodIndex <=
             stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
             PeriodIndex++) {

          if (VisitPeriodInNeighbourhood3[PeriodIndex]) {
            std::cout << "Shift-Before -> Period: " +
                             std::to_string(PeriodIndex)
                      << std::endl;

            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();

            // Find candidate solution
            std::vector<MineBlock *> blocks(
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].begin(),
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].end());

            std::vector<double> objResults(
                blocks.size(), -std::numeric_limits<double>::infinity());

#pragma omp parallel for schedule(dynamic)
            for (int idx = 0; idx < (int)blocks.size(); idx++) {
              if (!threadLocalOpt || threadLocalData != this->Data) {
                delete threadLocalOpt;
                threadLocalOpt = new ProcessingOptimizer(this->Data);
                threadLocalData = this->Data;
              }
              objResults[idx] = this->TestShiftBefore(
                  (*(*this->Data)
                        .GetOreBody())[blocks[idx]->XIndex][blocks[idx]->YIndex]
                                      [blocks[idx]->ZIndex],
                  *threadLocalOpt);
            }

            for (int idx = 0; idx < (int)blocks.size(); idx++) {
              if (std::isfinite(objResults[idx]) &&
                  objResults[idx] >= CandidateObjectiveValue) {
                CandidateObjectiveValue = objResults[idx];
                CandidateBlock = blocks[idx];
              }
            }

            // If candidate solution supercedes incumbent, then candidate
            // becomes the new incumbent
            if (CandidateObjectiveValue >= (*(*this->Data).GetNPV())) {

              // std::cout << "CandidateObjectiveValue: " <<
              // std::to_string(CandidateObjectiveValue) << " NPV: " +
              // std::to_string((*(*this->Data).GetNPV())) << std::endl;
              if ((CandidateObjectiveValue - (*(*this->Data).GetNPV())) >
                  std::max(1.0, std::abs(*Data->GetNPV() +
                                         Data->DiscountedInvestment())) *
                      0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                std::cout << "Valor Despues: " +
                                 std::to_string(CandidateObjectiveValue)
                          << std::endl;
                (*(*this->Data).GetNPV()) = CandidateObjectiveValue;
              }
              // std::cout << "Shift-Before -> Valor Antes NPV: " +
              // std::to_string((*(*this->Data).GetNPV())) << std::endl;

              // std::cout << "Shif-Before de: " << (*CandidateBlock).XIndex <<
              // " - " << (*CandidateBlock).YIndex << " - " <<
              // (*CandidateBlock).ZIndex << std::endl;
              this->ExecuteShiftBefore(*CandidateBlock);
              // std::cout << "Shift-Before -> Valor Despues NPV: " +
              // std::to_string((*(*this->Data).GetNPV())) << std::endl;
              VisitNeighbourhood1 = true;
              VisitNeighbourhood2 = true;
              VisitPeriodInNeighbourhood1[PeriodIndex - 1] =
                  true; // may need override "false" from previous pass
              VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              if (Data->VariablePeriodParameters) {
                std::fill(VisitPeriodInNeighbourhood1.begin(),
                          VisitPeriodInNeighbourhood1.end(), true);
                std::fill(VisitPeriodInNeighbourhood2.begin(),
                          VisitPeriodInNeighbourhood2.end(), true);
                std::fill(VisitPeriodInNeighbourhood3.begin(),
                          VisitPeriodInNeighbourhood3.end(), true);
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;

              if (PeriodIndex < stoi((*(*this->Data).GetConfiguration())
                                         .at("NumberOfPeriods"))) {
                VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;
              }
            } else {
              VisitPeriodInNeighbourhood3[PeriodIndex] = false;
            }
          }
        } // End For PeriodIndex
      } while (SolutionHasImprovedInCurrentNeighbourhood);

      Termino = std::chrono::high_resolution_clock::now();

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: "
                << std::chrono::duration<double>(Termino - Inicio).count()
                << " s." << std::endl;
      // std::cout << "    Ok" << std::endl;

    } // End of the If (VisitNeighbourhood3)

    /*std::cout << "Despues de Shift Before" << std::endl;
    std::cout << "SolutionHasImproved: " << SolutionHasImproved << std::endl;
    std::cout << "PassesWithoutImprovement: " << PassesWithoutImprovement <<
    std::endl; std::cout << "Visitar Exchange: " << VisitNeighbourhood1 <<
    std::endl; std::cout << "Visitar Shift-After: " << VisitNeighbourhood2 <<
    std::endl; std::cout << "Visitar Shift-Before: " << VisitNeighbourhood3 <<
    std::endl;*/

    if (SolutionHasImproved) {
      PassesWithoutImprovement = 0;
    } else {
      PassesWithoutImprovement++;
    }

  } while (PassesWithoutImprovement < MaximumPassesWithoutImprovement);

  // std::cout << "  Optimized NPV: " +
  // std::to_string((*(*this->Data).GetNPV())) << std::endl;

  if (!isRerun &&
      (*(*this->Data).GetConfiguration()).count("RedistributeEmptyPeriods") &&
      (*(*this->Data).GetConfiguration()).at("RedistributeEmptyPeriods") ==
          "true") {
    bool hasEmptyGap = false;
    int lastFilledPeriod = -1;
    for (int p = 0; p < numPeriods; p++) {
      if ((*(*this->Data).GetBlocksInPeriod())[p].size() > 0) {
        if (lastFilledPeriod >= 0 && p - lastFilledPeriod > 1) {
          hasEmptyGap = true;
        }
        lastFilledPeriod = p;
      }
    }
    if (hasEmptyGap) {
      std::cout << "->Periodos vacios detectados. Redistribuyendo bloques..."
                << std::endl;
      this->RedistributeEmptyPeriods();
      std::cout << "\n->Corriendo segunda pasada de VND..." << std::endl;
      this->GetOptimizedSolution(true);
    }
  }
}

void Optimization::MakePostponableMineBlockList(
    int periodIndex, std::forward_list<MineBlock *> &postponableMineBlockList) {
  // Clear existing content of list
  postponableMineBlockList.clear();

  for (MineBlockSet::iterator mineBlockIterator =
           (*(*this->Data).GetBlocksInPeriod())[periodIndex].begin();
       mineBlockIterator !=
       (*(*this->Data).GetBlocksInPeriod())[periodIndex].end();
       ++mineBlockIterator) {
    if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] <
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator]) {
      postponableMineBlockList.push_front(*mineBlockIterator);
    }
  }
}

void Optimization::MakeExpeditableMineBlockList(
    int periodIndex, std::forward_list<MineBlock *> &expeditableMineBlockList) {
  expeditableMineBlockList.clear();

  for (MineBlockSet::iterator mineBlockIterator =
           (*(*this->Data).GetBlocksInPeriod())[periodIndex].begin();
       mineBlockIterator !=
       (*(*this->Data).GetBlocksInPeriod())[periodIndex].end();
       ++mineBlockIterator) {
    // if ((*mineBlockIterator)->XIndex == 1 and (*mineBlockIterator)->YIndex ==
    // 16 and (*mineBlockIterator)->ZIndex == 1){
    //   std::cout << "ERROR.................... ERROR" << std::endl;
    // }
    if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] >
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator]) {
      expeditableMineBlockList.push_front(*mineBlockIterator);
    }
  }
}

int Optimization::BestEarlierPeriod(MineBlock &b,
                                    ProcessingOptimizer &optimizer) {
  const int current = Data->GetExtractionPeriodOfBlock()->at(&b);
  int best = current - 1;
  if (!Data->VariablePeriodParameters)
    return best;
  double value = -std::numeric_limits<double>::infinity();
  // Variable economics or closed periods must not block entry into earlier
  // periods.
  for (int target = current - 1; target >= 0; --target) {
    double candidate = TestShiftBeforeTo(b, optimizer, target);
    if (candidate > value) {
      value = candidate;
      best = target;
    }
  }
  return best;
}

double Optimization::TestShiftBefore(MineBlock &b,
                                     ProcessingOptimizer &optimizer) {
  return TestShiftBeforeTo(b, optimizer, BestEarlierPeriod(b, optimizer));
}

double Optimization::TestShiftBeforeTo(
    MineBlock &b, ProcessingOptimizer &processingOptimizerInstance,
    int TargetPeriod) {

  int numPeriods =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  MineBlockSet TransferredBlocks;
  std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
  int CurrentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  // TargetPeriod may skip closed or uneconomic periods.
  double RemainingMineTonnageCapacity =
      (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[TargetPeriod] -
      (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod];
  double TransferredMiningTonnage = 0;
  ActiveBlocks.push_front(&b);
  TransferredBlocks.insert(&b);

  int currentComparisons = 0;

  do {
    for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
             ActiveBlocks.begin();
         MineBlockIteratorList != ActiveBlocks.end(); ++MineBlockIteratorList) {
      TransferredMiningTonnage +=
          (*this->Data).GetRockTonnageOfMineBlock(*MineBlockIteratorList);
    }

    if (TransferredMiningTonnage > RemainingMineTonnageCapacity) {
      return (-std::numeric_limits<double>::infinity());
    }

    do {
      currentComparisons++;
      // The following FOR counts the number of predecessors that the block has.
      // In case this number is below 9 means one or more boundaries have been
      // reached; therefore, the solution is not feasible.
      double NumberOfPredecessors = 0;

      for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockIteratorList !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockIteratorList) {
        // Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no
        // sea parte del ULP para que se deseche la opción.
        std::unordered_set<int>::const_iterator got =
            (*(*this->Data).GetConsecutivePositions())
                .find((*MineBlockIteratorList)->ConsecutivePosition);
        if ((got == (*(*this->Data).GetConsecutivePositions()).end()) or
            (numPeriods != CurrentPeriod and
             (*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
                 numPeriods)) {
          return (-std::numeric_limits<double>::infinity());
        }
        int predecessorPeriod =
            Data->GetExtractionPeriodOfBlock()->at(*MineBlockIteratorList);
        if (predecessorPeriod > TargetPeriod &&
            predecessorPeriod != CurrentPeriod)
          return (-std::numeric_limits<double>::infinity());
        NumberOfPredecessors++;
      }
      // If NumberOfPredecessors == 0 means that the block is in Z = 1.
      //  Only one block is needed to invalidate the entire attempt.
      if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9) {
        return (-std::numeric_limits<double>::infinity());
      }

      // This FOR takes the first mineblock of the forward_list ActiveBlocks,
      // and identifies the predecessors
      for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockIteratorList !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockIteratorList) {
        // This IF makes sure that the mineblocks to be considered must be from
        // the period Current (that is part of the VND)
        // Besides, It avoids that a mineblock can be considered more than once
        if (((*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
             CurrentPeriod) and
            (TransferredBlocks.find(*MineBlockIteratorList) ==
             TransferredBlocks.end())) {

          // The predecessor blocks of the mineblock, are added to the list
          // UnexploredBlocks
          UnexploredBlocks.push_front(*MineBlockIteratorList);
          // The predecessor blocks are now considered as transferred
          TransferredBlocks.insert(*MineBlockIteratorList);
        }
      }

      // It is deleted the first mineblock of the forward_list ActiveBlocks
      ActiveBlocks.pop_front();
    } while (!ActiveBlocks.empty());

    // The mineblocks storages in UnexploredBlocks are moved to ActiveBlocks to
    // be analyzed in a future loop of the Do-While
    ActiveBlocks.swap(UnexploredBlocks);

  } while (!ActiveBlocks.empty());

  // Processing stream
  MineBlockSet Empty;
  return (processingOptimizerInstance.Test(CurrentPeriod, TransferredBlocks,
                                           TargetPeriod, Empty));
}

void Optimization::ExecuteShiftBefore(MineBlock &b) {
  int CurrentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int TargetPeriod = BestEarlierPeriod(b, *ProcessingOptimizerInstance);
  std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
  MineBlockSet TransferredBlocks;

  ActiveBlocks.push_front(&b);
  TransferredBlocks.insert(&b);
  // The Initial change is carried out
  // std::cout << "Change carried out!" << std::endl;
  (*(*this->Data).GetBlocksInPeriod())[CurrentPeriod].erase(&b);
  (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(&b);
  (*(*this->Data).GetExtractionPeriodOfBlock())[&b] = TargetPeriod;

  do {
    do {
      for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockListIterator !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockListIterator) {
        if ((*(*this->Data)
                  .GetExtractionPeriodOfBlock())[*MineBlockListIterator] ==
            CurrentPeriod) {
          UnexploredBlocks.push_front(*MineBlockListIterator);
          TransferredBlocks.insert(*MineBlockListIterator);
          (*(*this->Data).GetBlocksInPeriod())[CurrentPeriod].erase(
              *MineBlockListIterator);
          (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(
              *MineBlockListIterator);
          (*(*this->Data)
                .GetExtractionPeriodOfBlock())[*MineBlockListIterator] =
              TargetPeriod;
        }
      }
      ActiveBlocks.pop_front();

    } while (!ActiveBlocks.empty());

    ActiveBlocks.swap(UnexploredBlocks);

  } while (!ActiveBlocks.empty());

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
             (*BlockSetIterator)->ImmediateSuccessorBlocks.begin();
         MineBlockListIterator !=
         (*BlockSetIterator)->ImmediateSuccessorBlocks.end();
         ++MineBlockListIterator) {
      if (CurrentPeriod ==
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*MineBlockListIterator]) {
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*MineBlockListIterator] = 0;
        for (std::forward_list<MineBlock *>::iterator MineBlockListIterator2 =
                 (*MineBlockListIterator)->ImmediatePredecessorBlocks.begin();
             MineBlockListIterator2 !=
             (*MineBlockListIterator)->ImmediatePredecessorBlocks.end();
             ++MineBlockListIterator2) {
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*MineBlockListIterator2] >
              (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                  [*MineBlockListIterator]) {
            (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                [*MineBlockListIterator] =
                    (*(*this->Data).GetExtractionPeriodOfBlock())
                        [*MineBlockListIterator2];
          }
        }
      }
    }
  }

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
             (*BlockSetIterator)->ImmediatePredecessorBlocks.begin();
         MineBlockListIterator !=
         (*BlockSetIterator)->ImmediatePredecessorBlocks.end();
         ++MineBlockListIterator) {
      if (TargetPeriod <
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*MineBlockListIterator]) {
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*MineBlockListIterator] = TargetPeriod;
      }
    }
  }

  int numPeriodsSB =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    if (CurrentPeriod < numPeriodsSB) {
      (*(*this->Data).GetMiningTonnageOfPeriod())[CurrentPeriod] -=
          (*this->Data).GetRockTonnageOfMineBlock(*BlockSetIterator);
    }
    (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod] +=
        (*this->Data).GetRockTonnageOfMineBlock(*BlockSetIterator);
    (*(*this->Data).GetExpectedMiningCost()) +=
        (*BlockSetIterator)->ExpectedCostOfMiningBlockInPeriod[TargetPeriod] -
        (*BlockSetIterator)->ExpectedCostOfMiningBlockInPeriod[CurrentPeriod];
    //(*(*this->Data).GetExpectedMiningPrice()) +=
    //(*BlockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[TargetPeriod] -
    //(*BlockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[CurrentPeriod];
  }
  // std::cout << "Termina el Execute Shift-Before" << std::endl;
  // Update processing optimization data
  MineBlockSet Empty;
  (*this->ProcessingOptimizerInstance)
      .Execute(CurrentPeriod, TransferredBlocks, TargetPeriod, Empty);
}

double
Optimization::TestExchange(MineBlock &b, MineBlock &bp,
                           ProcessingOptimizer &processingOptimizerInstance) {
  int numPeriods =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  int initialPeriodOfB = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int initialPeriodOfBPrime =
      (*(*this->Data).GetExtractionPeriodOfBlock())[&bp];

  // Verify that mine tonnage constraint is satisfied. Otherwise, return
  // (-infinity)
  if ((*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfB] +
              (*this->Data).GetRockTonnageOfMineBlock(&bp) -
              (*this->Data).GetRockTonnageOfMineBlock(&b) >
          (*(*this->Data)
                .GetMaximumMiningTonnageOfPeriod())[initialPeriodOfB] or
      (*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfBPrime] +
              (*this->Data).GetRockTonnageOfMineBlock(&b) -
              (*this->Data).GetRockTonnageOfMineBlock(&bp) >
          (*(*this->Data)
                .GetMaximumMiningTonnageOfPeriod())[initialPeriodOfBPrime]) {
    return (-std::numeric_limits<double>::infinity());
  }

  double NumberOfPredecessors = 0;

  for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
           b.ImmediatePredecessorBlocks.begin();
       MineBlockIteratorList != b.ImmediatePredecessorBlocks.end();
       ++MineBlockIteratorList) {
    // Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no sea
    // parte del ULP para que sedeseche la opción.
    std::unordered_set<int>::const_iterator got =
        (*(*this->Data).GetConsecutivePositions())
            .find((*MineBlockIteratorList)->ConsecutivePosition);

    if (got == (*(*this->Data).GetConsecutivePositions()).end() or
        (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
            numPeriods or
        (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] >
            initialPeriodOfB) {
      return (-std::numeric_limits<double>::infinity());
    }
    NumberOfPredecessors++;
  }
  // If NumberOfPredecessors == 0 means that the block is at the surface (Z ==
  // MaxZ), so it has no blocks above to be extracted first. In that case the
  // loop body is skipped entirely and the count stays at 0, which is a valid
  // scenario. Only one block is needed to invalidate the entire attempt.
  if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9) {
    // std::cout << "Se corta dentro de la cantidad de Number of Predecessors: "
    // + std::to_string(NumberOfPredecessors) << std::endl;
    return (-std::numeric_limits<double>::infinity());
  }

  NumberOfPredecessors = 0;

  for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
           bp.ImmediatePredecessorBlocks.begin();
       MineBlockIteratorList != bp.ImmediatePredecessorBlocks.end();
       ++MineBlockIteratorList) {
    // Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no sea
    // parte del ULP para que se deseche la opción.
    std::unordered_set<int>::const_iterator got =
        (*(*this->Data).GetConsecutivePositions())
            .find((*MineBlockIteratorList)->ConsecutivePosition);

    if (got == (*(*this->Data).GetConsecutivePositions()).end() or
        (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
            numPeriods or
        (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] >
            initialPeriodOfBPrime) {
      return (-std::numeric_limits<double>::infinity());
    }
    NumberOfPredecessors++;
  }
  // Only one block is needed to invalidate the entire attempt.
  if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9) {
    return (-std::numeric_limits<double>::infinity());
  }

  // Verify that predecessor excavation contraints are satisfied. Otherwise,
  // return (-infinity)
  if (initialPeriodOfB < initialPeriodOfBPrime) {
    // Block b cannot be exchanged forward with bp if bp is a successor of b
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             b.ImmediateSuccessorBlocks.begin();
         mineBlockIterator != b.ImmediateSuccessorBlocks.end();
         ++mineBlockIterator)
      if (*mineBlockIterator == &bp) {
        return (-std::numeric_limits<double>::infinity());
      }

    // Block b cannot be postponed beyond the its (immediate) successors
    // Note: this comparison is not necessary if b has been predetermined to be
    // postponable (see MakePostponableMineBlockList method)
    if (initialPeriodOfBPrime >
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[&b]) {
      return (-std::numeric_limits<double>::infinity());
    }

    // Block bp cannot be expedited ahead of its (immediate) predecessors
    // Note: this comparison is not necessary if bp has been predetermined to be
    // expeditable (see MakeExpeditableMineBlockList method)
    if (initialPeriodOfB <
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[&bp]) {
      return (-std::numeric_limits<double>::infinity());
    }
  } else {
    // Block b cannot be exchanged backward with bp if bp is a predecessor of b
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             b.ImmediatePredecessorBlocks.begin();
         mineBlockIterator != b.ImmediatePredecessorBlocks.end();
         ++mineBlockIterator)
      if (*mineBlockIterator == &bp) {
        return (-std::numeric_limits<double>::infinity());
      }

    // Block b cannot be expedited ahead of its (immediate) predecessors
    // Note: this comparison is not necessary if b has been predetermined to be
    // expeditable (see MakeExpeditableMineBlockList method)
    if (initialPeriodOfBPrime <
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[&b]) {
      return (-std::numeric_limits<double>::infinity());
    }

    // Block bp cannot be postponed beyond the its (immediate) successors
    // Note: this comparison is not necessary if bp has been predetermined to be
    // expeditable (see MakeExpeditableMineBlockList method)
    if (initialPeriodOfB >
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[&bp]) {
      return (-std::numeric_limits<double>::infinity());
    }
  }

  MineBlockSet TransferredBlockB;
  MineBlockSet TransferredBlockBP;
  TransferredBlockB.insert(&b);
  TransferredBlockBP.insert(&bp);

  return (processingOptimizerInstance.Test(initialPeriodOfB, TransferredBlockB,
                                           initialPeriodOfBPrime,
                                           TransferredBlockBP));
}

void Optimization::ExecuteExchange(MineBlock &b, MineBlock &bp) {
  int numPeriods =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  int initialPeriodOfB = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int initialPeriodOfBPrime =
      (*(*this->Data).GetExtractionPeriodOfBlock())[&bp];

  // Update BlocksInPeriod
  (*(*this->Data).GetBlocksInPeriod())[initialPeriodOfB].erase(&b);
  (*(*this->Data).GetBlocksInPeriod())[initialPeriodOfBPrime].insert(&b);
  (*(*this->Data).GetBlocksInPeriod())[initialPeriodOfB].insert(&bp);
  (*(*this->Data).GetBlocksInPeriod())[initialPeriodOfBPrime].erase(&bp);

  // Update ExtractionPeriodOfBlock
  (*(*this->Data).GetExtractionPeriodOfBlock())[&b] = initialPeriodOfBPrime;
  (*(*this->Data).GetExtractionPeriodOfBlock())[&bp] = initialPeriodOfB;

  // Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of
  // b
  if (initialPeriodOfBPrime >
      initialPeriodOfB) // if b has been postposed then it may become a new
                        // determinant
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             b.ImmediateSuccessorBlocks.begin();
         mineBlockIterator != b.ImmediateSuccessorBlocks.end();
         ++mineBlockIterator) {
      if (initialPeriodOfBPrime >
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*mineBlockIterator])
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator] = initialPeriodOfBPrime;
    }
  else if (initialPeriodOfBPrime <
           initialPeriodOfB) // if b has been expedited then there may be cases
                             // where it had been, and is no longer, a
                             // determinant
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             b.ImmediateSuccessorBlocks.begin();
         mineBlockIterator != b.ImmediateSuccessorBlocks.end();
         ++mineBlockIterator)
      if (initialPeriodOfB ==
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*mineBlockIterator]) { // check if it had been a determinant
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator] = 0;
        for (std::forward_list<MineBlock *>::iterator mineBlockIterator2 =
                 (*mineBlockIterator)->ImmediatePredecessorBlocks.begin();
             mineBlockIterator2 !=
             (*mineBlockIterator)->ImmediatePredecessorBlocks.end();
             ++mineBlockIterator2)
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*mineBlockIterator2] >
              (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                  [*mineBlockIterator])
            (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                [*mineBlockIterator] =
                    (*(*this->Data)
                          .GetExtractionPeriodOfBlock())[*mineBlockIterator2];
      }

  // Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of
  // bp
  if (initialPeriodOfB >
      initialPeriodOfBPrime) // if bp has been postposed then it may become a
                             // new determinant
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             bp.ImmediateSuccessorBlocks.begin();
         mineBlockIterator != bp.ImmediateSuccessorBlocks.end();
         ++mineBlockIterator) {
      if (initialPeriodOfB >
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*mineBlockIterator])
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator] = initialPeriodOfB;
    }
  else if (initialPeriodOfB <
           initialPeriodOfBPrime) // if bp has been expedited then there may be
                                  // cases where it had been, and is no longer,
                                  // a determinant
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             bp.ImmediateSuccessorBlocks.begin();
         mineBlockIterator != bp.ImmediateSuccessorBlocks.end();
         ++mineBlockIterator)
      if (initialPeriodOfBPrime ==
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*mineBlockIterator]) { // check if it had been a determinant
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator] = 0;
        for (std::forward_list<MineBlock *>::iterator mineBlockIterator2 =
                 (*mineBlockIterator)->ImmediatePredecessorBlocks.begin();
             mineBlockIterator2 !=
             (*mineBlockIterator)->ImmediatePredecessorBlocks.end();
             ++mineBlockIterator2)
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*mineBlockIterator2] >
              (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                  [*mineBlockIterator])
            (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                [*mineBlockIterator] =
                    (*(*this->Data)
                          .GetExtractionPeriodOfBlock())[*mineBlockIterator2];
      }

  // Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors
  // of b
  if (initialPeriodOfBPrime <
      initialPeriodOfB) // if b has been expedited then it may become a new
                        // determinant
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             b.ImmediatePredecessorBlocks.begin();
         mineBlockIterator != b.ImmediatePredecessorBlocks.end();
         ++mineBlockIterator) {
      if (initialPeriodOfBPrime <
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*mineBlockIterator])
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator] = initialPeriodOfBPrime;
    }
  else if (initialPeriodOfBPrime >
           initialPeriodOfB) // if b has been postponed then there may be cases
                             // where it had been, and is no longer, a
                             // determinant of
                             // EarliestImmediateSuccessorPeriodOfBlock
  {
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             b.ImmediatePredecessorBlocks.begin();
         mineBlockIterator != b.ImmediatePredecessorBlocks.end();
         ++mineBlockIterator)
      if (initialPeriodOfB ==
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*mineBlockIterator]) // check if it had been a determinant
      {
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator] = numPeriods;
        for (std::forward_list<MineBlock *>::iterator mineBlockIterator2 =
                 (*mineBlockIterator)->ImmediateSuccessorBlocks.begin();
             mineBlockIterator2 !=
             (*mineBlockIterator)->ImmediateSuccessorBlocks.end();
             ++mineBlockIterator2)
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*mineBlockIterator2] <
              (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
                  [*mineBlockIterator])
            (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
                [*mineBlockIterator] =
                    (*(*this->Data)
                          .GetExtractionPeriodOfBlock())[*mineBlockIterator2];
      }
  }

  // Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors
  // of bp
  if (initialPeriodOfB >
      initialPeriodOfBPrime) // if bp has been postposed then there may be cases
                             // where it had been, and is no longer, a
                             // determinant of
                             // EarliestImmediateSuccessorPeriodOfBlock
  {
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             bp.ImmediatePredecessorBlocks.begin();
         mineBlockIterator != bp.ImmediatePredecessorBlocks.end();
         ++mineBlockIterator)
      if (initialPeriodOfBPrime ==
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*mineBlockIterator]) // check if it had been a determinant
      {
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator] = numPeriods;
        for (std::forward_list<MineBlock *>::iterator mineBlockIterator2 =
                 (*mineBlockIterator)->ImmediateSuccessorBlocks.begin();
             mineBlockIterator2 !=
             (*mineBlockIterator)->ImmediateSuccessorBlocks.end();
             ++mineBlockIterator2)
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*mineBlockIterator2] <
              (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
                  [*mineBlockIterator])
            (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
                [*mineBlockIterator] =
                    (*(*this->Data)
                          .GetExtractionPeriodOfBlock())[*mineBlockIterator2];
      }
  } else if (initialPeriodOfB <
             initialPeriodOfBPrime) // if bp has expedited then it may become a
                                    // new determinant
    for (std::forward_list<MineBlock *>::iterator mineBlockIterator =
             bp.ImmediatePredecessorBlocks.begin();
         mineBlockIterator != bp.ImmediatePredecessorBlocks.end();
         ++mineBlockIterator)
      if (initialPeriodOfB <
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*mineBlockIterator])
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator] = initialPeriodOfB;

  // Update MiningTonnageOfPeriod
  (*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfB] +=
      (*this->Data).GetRockTonnageOfMineBlock(&bp) -
      (*this->Data).GetRockTonnageOfMineBlock(&b);
  (*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfBPrime] +=
      (*this->Data).GetRockTonnageOfMineBlock(&b) -
      (*this->Data).GetRockTonnageOfMineBlock(&bp);

  // Update ExpectedMiningCost
  (*(*this->Data).GetExpectedMiningCost()) +=
      b.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfBPrime] -
      b.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfB] +
      bp.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfB] -
      bp.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfBPrime];

  // Update ExpectedPriceCost
  //(*(*this->Data).GetExpectedMiningPrice())  +=
  // b.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfBPrime]
  //				 -
  // b.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfB]
  //				 +
  // bp.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfB]
  //				 -
  // bp.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfBPrime];

  // Update processing optimization data
  MineBlockSet TransferredBlockB;
  MineBlockSet TransferredBlockBP;
  TransferredBlockB.insert(&b);
  TransferredBlockBP.insert(&bp);
  (*this->ProcessingOptimizerInstance)
      .Execute(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime,
               TransferredBlockBP);
}

double
Optimization::TestShiftAfter(MineBlock &b,
                             ProcessingOptimizer &processingOptimizerInstance) {
  int currentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int targetPeriod = currentPeriod + 1;
  // std::cout << std::to_string(currentPeriod) + " - " +
  // std::to_string(targetPeriod) << std::endl;
  std::forward_list<MineBlock *>::iterator mineBlockIterator;
  std::forward_list<MineBlock *> activeBlocks, unexploredBlocks;
  MineBlockSet transferredBlocks;

  // Verify that mine tonnage constraint is satisfied, using
  // breadth-first-search.  Otherwise, return (-infinity)
  double remainingMineTonnageCapacity =
      (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[targetPeriod] -
      (*(*this->Data).GetMiningTonnageOfPeriod())[targetPeriod];
  double transferredMiningTonnage = 0.0;
  activeBlocks.push_front(&b);
  transferredBlocks.insert(&b);
  do {
    // Tally tonnage across breadth
    for (mineBlockIterator = activeBlocks.begin();
         mineBlockIterator != activeBlocks.end(); ++mineBlockIterator) {
      transferredMiningTonnage +=
          (*this->Data).GetRockTonnageOfMineBlock(*mineBlockIterator);
    }

    // Check if mine tnnage capacity is violated
    if (transferredMiningTonnage > remainingMineTonnageCapacity)
      return (-std::numeric_limits<double>::infinity());

    // Discover next layer of unexplored blocks,
    do {
      for (mineBlockIterator =
               activeBlocks.front()->ImmediateSuccessorBlocks.begin();
           mineBlockIterator !=
           activeBlocks.front()->ImmediateSuccessorBlocks.end();
           ++mineBlockIterator) {
        // Se pregunta si el bloque pertenece al UPL. Sólo se consideran bloques
        // que pertenecen al UPL.
        std::unordered_set<int>::const_iterator got =
            (*(*this->Data).GetConsecutivePositions())
                .find((*mineBlockIterator)->ConsecutivePosition);

        if ((got != (*(*this->Data).GetConsecutivePositions()).end()) and
            ((*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*mineBlockIterator] ==
             currentPeriod) and
            (transferredBlocks.find(*mineBlockIterator) ==
             transferredBlocks.end()))
        // if
        // (((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator]
        // == currentPeriod) and (transferredBlocks.find(*mineBlockIterator) ==
        // transferredBlocks.end())) //make sure that the block does not get
        // visited twice
        {
          unexploredBlocks.push_front(*mineBlockIterator);
          transferredBlocks.insert(*mineBlockIterator);
        }
      }
      activeBlocks.pop_front();
    } while (!activeBlocks.empty());

    // Advance to the the next layer of blocks
    activeBlocks.swap(unexploredBlocks);
  } while (!activeBlocks.empty());

  MineBlockSet Empty;
  return (processingOptimizerInstance.Test(currentPeriod, transferredBlocks,
                                           targetPeriod, Empty));
}

void Optimization::ExecuteShiftAfter(MineBlock &b) {
  int numPeriods =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  int currentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int targetPeriod = currentPeriod + 1;
  std::forward_list<MineBlock *>::iterator mineBlockIterator,
      mineBlockIterator2;
  std::forward_list<MineBlock *> activeBlocks, unexploredBlocks;
  MineBlockSet transferredBlocks;
  MineBlockSet::iterator blockSetIterator;
  // GradeToRockAndMetalTonnageMapList transferredScenarioRockAndMetalTonnages;

  // Construct set of blocks to be transferred using breadth-wise traversal
  // while updating BlocksInPeriod and ExtractionPeriodOfBlock
  activeBlocks.push_front(&b);
  transferredBlocks.insert(&b);
  (*(*this->Data).GetBlocksInPeriod())[currentPeriod].erase(&b);
  (*(*this->Data).GetBlocksInPeriod())[targetPeriod].insert(&b);
  (*(*this->Data).GetExtractionPeriodOfBlock())[&b] = targetPeriod;
  do {
    // Discover next layer of unexplored blocks
    do {
      for (mineBlockIterator =
               activeBlocks.front()->ImmediateSuccessorBlocks.begin();
           mineBlockIterator !=
           activeBlocks.front()->ImmediateSuccessorBlocks.end();
           ++mineBlockIterator) {
        // Se pregunta si el bloque pertenece al UPL. Sólo se consideran bloques
        // que pertenecen al UPL.
        std::unordered_set<int>::const_iterator got =
            (*(*this->Data).GetConsecutivePositions())
                .find((*mineBlockIterator)->ConsecutivePosition);

        if (got != (*(*this->Data).GetConsecutivePositions()).end() and
            (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] ==
                currentPeriod) {
          // if
          // ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator]
          // == currentPeriod){
          unexploredBlocks.push_front(*mineBlockIterator);
          transferredBlocks.insert(*mineBlockIterator);
          (*(*this->Data).GetBlocksInPeriod())[currentPeriod].erase(
              *mineBlockIterator);
          (*(*this->Data).GetBlocksInPeriod())[targetPeriod].insert(
              *mineBlockIterator);
          (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] =
              targetPeriod;
        }
      }
      activeBlocks.pop_front();
    } while (!activeBlocks.empty());

    // Advance to the the next layer of blocks
    activeBlocks.swap(unexploredBlocks);
  } while (!activeBlocks.empty());

  // Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of
  // the transfered blocks
  for (blockSetIterator = transferredBlocks.begin();
       blockSetIterator != transferredBlocks.end(); ++blockSetIterator)
    // The transfered blocks are being postponed, hence may become new
    // determinants for LastestImmediatePredecessorPeriodOfBlock
    for (mineBlockIterator =
             (*blockSetIterator)->ImmediateSuccessorBlocks.begin();
         mineBlockIterator !=
         (*blockSetIterator)->ImmediateSuccessorBlocks.end();
         ++mineBlockIterator)
      if (targetPeriod >
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*mineBlockIterator])
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator] = targetPeriod;

  // Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors
  // of the transfered blocks
  for (blockSetIterator = transferredBlocks.begin();
       blockSetIterator != transferredBlocks.end(); ++blockSetIterator)
    // The transfered blocks are being postponed. There are hence cases where
    // these blocks had been, and are no longer, determinantes of
    // EarliestImmediateSuccessorPeriodOfBlock
    for (mineBlockIterator =
             (*blockSetIterator)->ImmediatePredecessorBlocks.begin();
         mineBlockIterator !=
         (*blockSetIterator)->ImmediatePredecessorBlocks.end();
         ++mineBlockIterator)
      if (currentPeriod ==
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*mineBlockIterator]) { // check if it had been a determinant
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator] = numPeriods;
        for (mineBlockIterator2 =
                 (*mineBlockIterator)->ImmediateSuccessorBlocks.begin();
             mineBlockIterator2 !=
             (*mineBlockIterator)->ImmediateSuccessorBlocks.end();
             ++mineBlockIterator2)
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*mineBlockIterator2] <
              (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
                  [*mineBlockIterator])
            (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
                [*mineBlockIterator] =
                    (*(*this->Data)
                          .GetExtractionPeriodOfBlock())[*mineBlockIterator2];
      }

  // Excecute transfer in mining tonnage
  for (blockSetIterator = transferredBlocks.begin();
       blockSetIterator != transferredBlocks.end(); ++blockSetIterator) {
    (*(*this->Data).GetMiningTonnageOfPeriod())[currentPeriod] -=
        (*this->Data).GetRockTonnageOfMineBlock(*blockSetIterator);
    if (targetPeriod < numPeriods) {
      (*(*this->Data).GetMiningTonnageOfPeriod())[targetPeriod] +=
          (*this->Data).GetRockTonnageOfMineBlock(*blockSetIterator);
    }
  }

  // Update ExpectedMiningCost and ExpectedMiningPrice
  for (blockSetIterator = transferredBlocks.begin();
       blockSetIterator != transferredBlocks.end(); ++blockSetIterator) {
    (*(*this->Data).GetExpectedMiningCost()) +=
        (*blockSetIterator)->ExpectedCostOfMiningBlockInPeriod[targetPeriod] -
        (*blockSetIterator)->ExpectedCostOfMiningBlockInPeriod[currentPeriod];
    //(*(*this->Data).GetExpectedMiningPrice()) +=
    //(*blockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[targetPeriod] -
    //(*blockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[currentPeriod];
  }

  MineBlockSet Empty;
  (*this->ProcessingOptimizerInstance)
      .Execute(currentPeriod, transferredBlocks, targetPeriod, Empty);
}

void Optimization::RedistributeEmptyPeriods() {
  int numPeriods =
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  double MiningCapacityParam =
      stod((*(*this->Data).GetConfiguration())["MiningCapacity"]);
  double TargetCapacity = MiningCapacityParam * 0.95;

  std::cout << "------------------------------------------------------------"
            << std::endl;
  std::cout << "->Running RedistributeEmptyPeriods post-VND correction..."
            << std::endl;

  for (int SourcePeriod = numPeriods - 1; SourcePeriod >= 1; --SourcePeriod) {
    int TargetPeriod = SourcePeriod - 1;

    std::vector<MineBlock *> BlocksToConsider;
    for (auto b : (*(*this->Data).GetBlocksInPeriod())[SourcePeriod]) {
      BlocksToConsider.push_back(b);
    }

    for (MineBlock *b : BlocksToConsider) {
      if ((*(*this->Data).GetExtractionPeriodOfBlock())[b] != SourcePeriod)
        continue;
      if ((*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod] >=
          TargetCapacity)
        break;

      std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
      MineBlockSet TransferredBlocks;

      ActiveBlocks.push_front(b);
      TransferredBlocks.insert(b);

      bool ValidChain = true;
      double TransferredMiningTonnage = 0.0;

      do {
        for (auto ab : ActiveBlocks) {
          TransferredMiningTonnage +=
              (*this->Data).GetRockTonnageOfMineBlock(ab);
        }

        if ((*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod] +
                TransferredMiningTonnage >
            TargetCapacity) {
          ValidChain = false;
          break;
        }

        do {
          MineBlock *current = ActiveBlocks.front();
          int NumberOfPredecessors = 0;

          for (auto pred : current->ImmediatePredecessorBlocks) {
            auto got = (*(*this->Data).GetConsecutivePositions())
                           .find(pred->ConsecutivePosition);
            int predPeriod =
                (*(*this->Data).GetExtractionPeriodOfBlock())[pred];

            if ((got == (*(*this->Data).GetConsecutivePositions()).end()) ||
                (SourcePeriod != numPeriods && predPeriod == numPeriods)) {
              ValidChain = false;
              break;
            }

            NumberOfPredecessors++;

            if (predPeriod == SourcePeriod &&
                TransferredBlocks.find(pred) == TransferredBlocks.end()) {
              UnexploredBlocks.push_front(pred);
              TransferredBlocks.insert(pred);
            }
          }

          if (!ValidChain)
            break;

          if (NumberOfPredecessors != 0 && NumberOfPredecessors < 9) {
            ValidChain = false;
            break;
          }

          ActiveBlocks.pop_front();
        } while (!ActiveBlocks.empty());

        ActiveBlocks.swap(UnexploredBlocks);
      } while (!ActiveBlocks.empty() && ValidChain);

      if (ValidChain) {
        for (auto block : TransferredBlocks) {
          (*(*this->Data).GetBlocksInPeriod())[SourcePeriod].erase(block);
          (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(block);
          (*(*this->Data).GetExtractionPeriodOfBlock())[block] = TargetPeriod;

          double rockTonnage = (*this->Data).GetRockTonnageOfMineBlock(block);
          (*(*this->Data).GetMiningTonnageOfPeriod())[SourcePeriod] -=
              rockTonnage;
          (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod] +=
              rockTonnage;

          (*(*this->Data).GetExpectedMiningCost()) +=
              block->ExpectedCostOfMiningBlockInPeriod[TargetPeriod] -
              block->ExpectedCostOfMiningBlockInPeriod[SourcePeriod];
        }
      }
    }
  }

  for (int periodIndex = 0; periodIndex <= numPeriods; periodIndex++) {
    for (auto b : (*(*this->Data).GetBlocksInPeriod())[periodIndex]) {
      (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[b] = 0;
      for (auto pred : b->ImmediatePredecessorBlocks) {
        int predPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[pred];
        if (predPeriod >
            (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[b]) {
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[b] =
              predPeriod;
        }
      }

      (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[b] =
          numPeriods;
      for (auto succ : b->ImmediateSuccessorBlocks) {
        int succPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[succ];
        if (succPeriod <
            (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[b]) {
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[b] =
              succPeriod;
        }
      }
    }
  }

  this->ProcessingOptimizerInstance->InitializeGlobalProcessingState();
}
