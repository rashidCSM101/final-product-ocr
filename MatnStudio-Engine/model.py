import torch.nn as nn
from modules.feature_extraction import HRNet_FeatureExtractor
from modules.sequence_modeling import BidirectionalLSTM
from modules.dropout_layer import dropout_layer
from modules.prediction import Attention


class Model(nn.Module):
    def __init__(self, opt):
        super(Model, self).__init__()
        self.opt = opt
        self.stages = {
            'Feat': opt.FeatureExtraction,
            'Seq': opt.SequenceModeling,
            'Pred': opt.Prediction
        }

        # High-Resolution Feature Extractor
        self.FeatureExtraction = HRNet_FeatureExtractor(opt.input_channel, opt.output_channel)
        self.FeatureExtraction_output = opt.output_channel
        self.AdaptiveAvgPool = nn.AdaptiveAvgPool2d((None, 1))

        # Temporal Dropout
        self.dropout1 = dropout_layer(opt.device)
        self.dropout2 = dropout_layer(opt.device)
        self.dropout3 = dropout_layer(opt.device)
        self.dropout4 = dropout_layer(opt.device)
        self.dropout5 = dropout_layer(opt.device)

        # Sequence Modeling (DBiLSTM)
        self.SequenceModeling = nn.Sequential(
            BidirectionalLSTM(self.FeatureExtraction_output, opt.hidden_size, opt.hidden_size),
            BidirectionalLSTM(opt.hidden_size, opt.hidden_size, opt.hidden_size)
        )
        self.SequenceModeling_output = opt.hidden_size

        # Prediction Stage (CTC)
        if opt.Prediction == 'CTC':
            self.Prediction = nn.Linear(self.SequenceModeling_output, opt.num_class)
        elif opt.Prediction == 'Attn':
            self.Prediction = Attention(self.SequenceModeling_output, opt.hidden_size, opt.num_class, opt.device)
        else:
            raise Exception('Prediction must be CTC or Attn')

    def forward(self, input, text=None, is_train=True):
        visual_feature = self.FeatureExtraction(input)
        visual_feature = self.AdaptiveAvgPool(visual_feature.permute(0, 3, 1, 2)).squeeze(3)

        if self.training:
            f1 = self.dropout1(visual_feature)
            contextual_feature = self.SequenceModeling(f1)
        else:
            f1 = self.dropout1(visual_feature)
            f2 = self.dropout2(visual_feature)
            f3 = self.dropout3(visual_feature)
            f4 = self.dropout4(visual_feature)
            f5 = self.dropout5(visual_feature)
            c1 = self.SequenceModeling(f1)
            c2 = self.SequenceModeling(f2)
            c3 = self.SequenceModeling(f3)
            c4 = self.SequenceModeling(f4)
            c5 = self.SequenceModeling(f5)
            contextual_feature = (c1.add(c2.add(c3.add(c4.add(c5))))) * (1 / 5)

        if self.stages['Pred'] == 'CTC':
            prediction = self.Prediction(contextual_feature.contiguous())
        else:
            prediction = self.Prediction(contextual_feature, text, is_train, batch_max_length=self.opt.batch_max_length)

        return prediction
