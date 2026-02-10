import sys
import os

from PyQt6 import QtWidgets, QtGui

from PyQt6.QtWidgets import *
from PyQt6.QtGui import *
from PyQt6.QtCore import *

import numpy as np
from PIL import Image
from paint_board import PaintBoard


#########################
class mattingWindow(QMainWindow):
    def __init__(self, parent=None):
        super(mattingWindow, self).__init__(parent)
        # self.setWindowModality(Qt.ApplicationModal)
        # print("init")
        self.resize(1200, 900)
        self.setWindowTitle('Annotating')

        #获取画板区域和颜色
        self.__paintBoard = PaintBoard(self, None)
        self.__colorList = ["white"]#QColor.colorNames()
        self.__labelKindList = ["block","pixel","bbox"]#QColor.colorNames()
        #UI初始化
        self.setUpUI()

        self.img_ori = None
        self.img_PIL = None
        self.trimap = None
        self.test_pred = None
        self.source_dir = None
        self.target_dir = None
        self.new_bg = np.ones((400, 400, 3), np.uint8)*255

    def save_alpha_Btn_callback(self):
        import cv2

        self.test_pred = self.__paintBoard.GetContentAsQImage()

        savePath = QFileDialog.getSaveFileName(self, 'Save Your Paint', self.base_filename)
        self.target_dir = os.path.dirname(savePath[0])
        print(f'{self.labelKind}_{self.base_filename}')
        # print(savePath)
        if savePath[0] == "":
            print("Save cancel")
            return

        import cv2
        self.test_pred = cv2.resize(self.test_pred,(self.img_PIL.width,self.img_PIL.height))
        cv2.imwrite(savePath[0], self.test_pred)


    def loadimg_Btn_callback(self):
        fileName,fileType = QtWidgets.QFileDialog.getOpenFileName(self, "Choose an img", os.getcwd(),
        "All Files(*)")

        print(fileName)
        if fileName == "":
            print("Select cancel")
            return
        # self.source_dir = os.path.dirname(fileName)
        self.base_filename = os.path.basename(fileName)
        # self.img_label = QLabel(f"{fileName}")
        # self.img_layout.addWidget(self.img_label)
        import cv2
        self.img_ori = cv2.imread(fileName, 1)

        label_width = self.img_imglabel.width()
        label_height = self.img_imglabel.height()

        # print(label_height, label_width)

        self.img_PIL = Image.fromarray(self.img_ori.astype('uint8')[:,:,::-1]).convert('RGB')#转换为PIL格式

        """对图片做resize和pad"""
        img_ori_disp = self.img_disp_preprocess(self.img_ori[:,:,::-1], label_width, label_height)

        """显示图片"""
        temp_imgSrc = QImage(img_ori_disp, img_ori_disp.shape[1], img_ori_disp.shape[0], img_ori_disp.shape[1]*3, QImage.Format.Format_RGB888)
        pixmap_imgSrc = QPixmap.fromImage(temp_imgSrc).scaled(label_width, label_height)
        self.img_imglabel.setPixmap(pixmap_imgSrc)
        # input_size = get_new_img_size(self.img_PIL.height,self.img_PIL.width, 512)
        # self.img_PIL = self.img_PIL.resize(input_size)
        # img = ImageDraw.Draw(self.img_PIL)
        # for i in range(8,self.img_PIL.width,8):
        #     for j in range(8,self.img_PIL.height,8):
        #         img.line((i, 0, i, self.img_PIL.height), fill='green', width=2)
        #         img.line((0,j, self.img_PIL.width,j), fill='green', width=2)

        """在画图板中显示图片"""
        self.__paintBoard.Reset_paintboard(self.img_PIL)
        print(self.img_PIL.size)


    def loadgt_Btn_callback(self):
        fileName,fileType = QtWidgets.QFileDialog.getOpenFileName(self, "Choose the ground truth", os.getcwd(),
        "All Files(*)")

        print(fileName)
        if fileName == "":
            print("Select cancel")
            return
        # self.source_dir = os.path.dirname(fileName)
        import cv2
        gt_ori = cv2.imread(fileName, 1)

        label_width = self.gt_imglabel.width()
        label_height = self.gt_imglabel.height()

        # print(label_height, label_width)

        # gt_PIL = Image.fromarray(gt_ori.astype('uint8')[:,:,::-1]).convert('RGB')#转换为PIL格式
        #
        # """对图片做resize和pad"""
        # img_ori_disp = self.img_disp_preprocess(gt_ori[:,:,::-1], label_width, label_height)
        #
        # """显示图片"""
        # temp_imgSrc = QImage(img_ori_disp, img_ori_disp.shape[1], img_ori_disp.shape[0], img_ori_disp.shape[1]*3, QImage.Format_RGB888)
        # pixmap_imgSrc = QPixmap.fromImage(temp_imgSrc).scaled(label_width, label_height)
        # self.gt_imglabel.setPixmap(pixmap_imgSrc)

        contours, hierarchy = cv2.findContours(gt_ori[:,:,00], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        area = []
        for k in range(len(contours)):
            area.append(cv2.contourArea(contours[k]))
        # 轮廓索引
        max_idx = np.argsort(np.array(area))
        mask = self.img_ori.copy()
        # 按轮廓索引填充颜色
        for idx in max_idx:
            # 填充轮廓
            mask = cv2.drawContours(mask, contours, idx, (0, 0, 255), cv2.FILLED)

        """对图片做resize和pad"""
        img_ori_disp = self.img_disp_preprocess(mask[:,:,::-1], label_width, label_height)

        """显示图片"""
        temp_imgSrc = QImage(img_ori_disp, img_ori_disp.shape[1], img_ori_disp.shape[0], img_ori_disp.shape[1]*3, QImage.Format_RGB888)
        pixmap_imgSrc = QPixmap.fromImage(temp_imgSrc).scaled(label_width, label_height)
        self.img_imglabel.setPixmap(pixmap_imgSrc)

    def img_disp_preprocess(self, img, label_width, label_height):#只能处理3通道图
        import cv2

        h, w, _ = img.shape

        h_resize = label_height#先将h resize到控件h
        resize = h_resize/h
        w_resize = w*resize
        if(w_resize > label_width):#如果图片宽度还是大于控件宽，则以w resize到控件宽为标准
            w_resize = label_width#先将w resize到控件w
            resize = w_resize/w
            h_resize = h*resize

        w_resize = int(w_resize)
        h_resize = int(h_resize)

        img_disp = cv2.resize(img, (w_resize, h_resize))

        pad_h = 0
        pad_w = 0
        if(h_resize < label_height):
            pad_h = int((label_height - h_resize)/2)
            img_disp = np.pad(img_disp, ((pad_h, pad_h), (pad_w, pad_w), (0,0)), mode='constant')
        elif(w_resize < label_width):
            pad_w = int((label_width - w_resize)/2)
            img_disp = np.pad(img_disp, ((pad_h, pad_h), (pad_w, pad_w), (0,0)), mode='constant')
        
        return img_disp

        #################################画板函数###########################
    def __fillLabelList(self, comboBox):

        index_block = 0
        index = 0
        for labelkind in self.__labelKindList:
            if labelkind == "block":
                index_block = index
            index += 1

            comboBox.addItem(labelkind,None)
            comboBox.setIconSize(QSize(120,20))
            comboBox.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)

        comboBox.setCurrentIndex(index_block)
        self.labelKind = self.__labelKindList[index_block]
    def on_LabelKindChange(self):
        index = self.__comboBox_labelKind.currentIndex()
        str = self.__labelKindList[index]
        self.__paintBoard.ChangeLabelKind(str)
        self.labelKind = str
    def __fillColorList(self, comboBox):

        index_black = 0
        index = 0
        for color in self.__colorList: 
            if color == "black":
                index_black = index
            index += 1
            pix = QPixmap(120,20)
            pix.fill(QColor(color))
            comboBox.addItem(QIcon(pix),None)
            comboBox.setIconSize(QSize(120,20))
            comboBox.setSizeAdjustPolicy(QComboBox.AdjustToContents)

        comboBox.setCurrentIndex(index_black)

    def on_PenColorChange(self):
        color_index = self.__comboBox_penColor.currentIndex()
        color_str = self.__colorList[color_index]
        self.__paintBoard.ChangePenColor(color_str)

    def on_PenThicknessChange(self):
        penThickness = self.__spinBox_penThickness.value()
        self.__paintBoard.ChangePenThickness(penThickness)

    def on_cbtn_Eraser_clicked(self):
        if self.__cbtn_Eraser.isChecked():
            self.__paintBoard.EraserMode = True #进入橡皮擦模式
        else:
            self.__paintBoard.EraserMode = False #退出橡皮擦模式

    #
    # def loadtrimap_Btn_callback(self):
    #     fileName,fileType = QtWidgets.QFileDialog.getOpenFileName(self, "从文件选取trimap", os.getcwd(),
    #     "All Files(*)")
    #
    #     print(fileName)
    #     if fileName == "":
    #         print("Select cancel")
    #         return
    #
    #     import cv2
    #     self.trimap = cv2.imread(fileName, 1)
    #
    #     """转PIL并加载到画板上"""
    #     trimap_PIL = Image.fromarray(self.trimap.astype('uint8')[:, :, -1]).convert('RGB')
    #     self.__paintBoard.Set_paint_image(trimap_PIL)
    #
    def setUpUI(self):
        #布局
        self.total_layout = QHBoxLayout()

        self.imgs_btn_layout = QVBoxLayout()

        self.img_layout = QVBoxLayout()
        self.gt_layout = QVBoxLayout()
        self.alpha_layout = QVBoxLayout()
        self.fg_layout = QVBoxLayout()
        self.result_layout = QVBoxLayout()

        self.imgs_row1_layout = QHBoxLayout()
        self.imgs_row2_layout = QHBoxLayout()
        self.imgs_layout = QVBoxLayout()

        self.btns_layout = QHBoxLayout()


        self.paint_board_layout = QHBoxLayout()
        self.paint_board_layout.setSpacing(10) #设置主布局内边距以及控件间距为10px
        self.paint_board_btns_layout = QVBoxLayout()
        self.paint_board_btns_layout.setContentsMargins(10, 10, 10, 10) #设置此子布局和内部控件的间距为10px


        # --图片标签
        self.img_label = QLabel("Input image")
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.gt_label = QLabel("Ground truth")
        self.gt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # self.alpha_label = QLabel("预测alpha\npredicted alpha")
        # self.alpha_label.setAlignment(Qt.AlignCenter)
        #
        # self.fg_label = QLabel("预测前景\npredicted FG")
        # self.fg_label.setAlignment(Qt.AlignCenter)
        #
        # self.result_label = QLabel("新图\ncomposition")
        # self.result_label.setAlignment(Qt.AlignCenter)


        # --图片
        self.img_imglabel = QLabel()
        self.img_imglabel.setFixedSize(400,400)
        self.img_imglabel.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.gt_imglabel = QLabel()
        self.gt_imglabel.setFixedSize(400,400)
        self.gt_imglabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # self.img_imglabel.setGeometry(0,0,400,400)
        # self.img_imglabel.setScaledContents(True)
        # self.picture = QPixmap('waveform.jpg')
        # self.piclabel.setPixmap(self.picture)
        # self.piclabel.setScaledContents(True)#是否填充

        # self.trimap_imglabel = QLabel()
        # self.trimap_imglabel.setFixedSize(300,300)

        # self.alpha_imglabel = QLabel()
        # self.alpha_imglabel.setFixedSize(300,300)

        # self.fg_imglabel = QLabel()
        # self.fg_imglabel.setFixedSize(300,300)
        #
        # self.result_imglabel = QLabel()
        # self.result_imglabel.setFixedSize(300,300)

        # --按钮
        #左下角
        self.loadimg_Btn= QPushButton("Load image\n(Ctrl+L)")
        self.loadimg_Btn.setShortcut("Ctrl+L")
        self.loadimg_Btn.clicked.connect(self.loadimg_Btn_callback)

        self.loadgt_Btn= QPushButton("Load ground truth\n(Ctrl+T)")
        self.loadgt_Btn.setShortcut("Ctrl+T")
        self.loadgt_Btn.clicked.connect(self.loadgt_Btn_callback)
        #
        # self.loadbg_Btn= QPushButton("加载背景\nload BG")
        # self.loadbg_Btn.clicked.connect(self.loadbg_Btn_callback)

        # self.pred_Btn= QPushButton("预测\npredict")
        # self.pred_Btn.clicked.connect(self.pred_Btn_callback)

        self.save_alpha_Btn= QPushButton("Save alpha\n(Ctrl+S)")
        self.save_alpha_Btn.setShortcut("Ctrl+S")
        self.save_alpha_Btn.clicked.connect(self.save_alpha_Btn_callback)
        #
        # self.save_fg_Btn= QPushButton("保存前景\nsave FG")
        # self.save_fg_Btn.clicked.connect(self.save_fg_Btn_callback)
        #
        # self.save_finalimg_Btn= QPushButton("保存新图\nsave composition")
        # self.save_finalimg_Btn.clicked.connect(self.save_finalimg_Btn_callback)


        #右上角
        self.__btn_Clear = QPushButton("Clear paint board\n(Ctrl+C)")
        self.__btn_Clear.setShortcut("Ctrl+C")
        # self.__btn_Clear.setParent(self) #设置父对象为本界面
        # self.__btn_Clear.setMaximumWidth(150)
        self.__btn_Clear.clicked.connect(self.__paintBoard.Clear)
        #
        # self.__btn_Load = QPushButton("加载trimap\nload trimap")
        # self.__btn_Load.setMaximumWidth(150)
        # self.__btn_Load.clicked.connect(self.loadtrimap_Btn_callback)
        #
        # self.__btn_Save = QPushButton("保存trimap\nsave trimap")
        # self.__btn_Save.setMaximumWidth(150)
        # self.__btn_Save.clicked.connect(self.on_btn_Save_Clicked)

        self.__cbtn_Eraser = QCheckBox("Eraser mode\n(Ctrl+E)")
        self.__cbtn_Eraser.setShortcut('Ctrl+E')
        # self.__cbtn_Eraser.setMaximumWidth(150)
        self.__cbtn_Eraser.clicked.connect(self.on_cbtn_Eraser_clicked)

        #占位符
        self.splitter = QSplitter(self)

        #粗细设置框标签
        self.__label_penThickness = QLabel(self)
        self.__label_penThickness.setText("Pen thickness")
        # self.__label_penThickness.setMaximumWidth(150)
        self.__label_penThickness.setFixedHeight(30)
        #
        #粗细设置框
        self.__spinBox_penThickness = QSpinBox(self)#设置粗细
        self.__spinBox_penThickness.setMaximum(60)
        self.__spinBox_penThickness.setMinimum(2)
        self.__spinBox_penThickness.setValue(15) #默认粗细为15
        self.__spinBox_penThickness.setSingleStep(2) #最小变化值为2
        self.__spinBox_penThickness.setMaximumWidth(150)
        self.__spinBox_penThickness.valueChanged.connect(self.on_PenThicknessChange)#关联spinBox值变化信号和函数on_PenThicknessChange

        thickness = self.__spinBox_penThickness.value()#立即将粗细设置框中的数字设置为画笔的粗细
        self.__paintBoard.ChangePenThickness(thickness)

        # #颜色下拉列表标签
        # self.__label_penColor = QLabel(self)
        # self.__label_penColor.setText("color")
        # self.__label_penColor.setMaximumWidth(150)
        # self.__label_penColor.setFixedHeight(20)
        #
        # #颜色下拉列表
        # self.__comboBox_penColor = QComboBox(self)
        # self.__fillColorList(self.__comboBox_penColor) #用各种颜色填充下拉列表
        # self.__comboBox_penColor.setMaximumWidth(150)
        # self.__comboBox_penColor.currentIndexChanged.connect(self.on_PenColorChange) #关联下拉列表的当前索引变更信号与函数on_PenColorChange


        #label kind下拉列表标签
        self.__label_labelKind = QLabel(self)
        self.__label_labelKind.setText("Label kind")
        # self.__label_labelKind.setMaximumWidth(150)
        self.__label_labelKind.setFixedHeight(30)

        #
        self.__comboBox_labelKind = QComboBox(self)
        self.__fillLabelList(self.__comboBox_labelKind)
        # self.__comboBox_labelKind.setMaximumWidth(150)
        self.__comboBox_labelKind.currentIndexChanged.connect(self.on_LabelKindChange) #关联下拉列表的当前索引变更信号与函数on_PenColorChange

        #局部布局添加控件
        #4个文本和img
        self.img_layout.addWidget(self.img_label)
        self.img_layout.addWidget(self.img_imglabel)

        # self.img_layout.addWidget(self.gt_label)
        # self.img_layout.addWidget(self.gt_imglabel)
        # self.img1_Widiget = QWidget()
        # self.img1_Widiget.setLayout(self.img1_layout)

        # self.alpha_layout.addWidget(self.alpha_label)
        # self.alpha_layout.addWidget(self.alpha_imglabel)

        # self.fg_layout.addWidget(self.fg_label)
        # self.fg_layout.addWidget(self.fg_imglabel)

        # self.result_layout.addWidget(self.result_label)
        # self.result_layout.addWidget(self.result_imglabel)


        #按钮
        self.img_layout.addWidget(self.loadimg_Btn)
        self.img_layout.addWidget(self.loadgt_Btn)
        # self.btns_layout.addWidget(self.pred_Btn)
        self.img_layout.addWidget(self.save_alpha_Btn)
        # self.btns_layout.addWidget(self.save_fg_Btn)
        # self.btns_layout.addWidget(self.save_finalimg_Btn)


        #画板区域
        self.paint_board_btns_layout.addWidget(self.__btn_Clear)
        # self.paint_board_btns_layout.addWidget(self.__btn_Save)
        # self.paint_board_btns_layout.addWidget(self.__btn_Load)
        self.paint_board_btns_layout.addWidget(self.__cbtn_Eraser)
        self.paint_board_btns_layout.addWidget(self.splitter)
        self.paint_board_btns_layout.addWidget(self.__label_penThickness)
        self.paint_board_btns_layout.addWidget(self.__spinBox_penThickness)
        # self.paint_board_btns_layout.addWidget(self.__label_penColor)
        # self.paint_board_btns_layout.addWidget(self.__comboBox_penColor)
        self.paint_board_btns_layout.addWidget(self.__label_labelKind)
        self.paint_board_btns_layout.addWidget(self.__comboBox_labelKind)

        self.paint_board_layout.addWidget(self.__paintBoard)
        self.paint_board_layout.addLayout(self.paint_board_btns_layout)


        #4个图结合在一起成为layout
        self.imgs_row1_layout.addLayout(self.img_layout)
        self.imgs_row1_layout.addLayout(self.alpha_layout)
        self.imgs_row2_layout.addLayout(self.gt_layout)
        # self.imgs_row2_layout.addLayout(self.result_layout)
        self.imgs_layout.addLayout(self.imgs_row1_layout)
        self.imgs_layout.addLayout(self.imgs_row2_layout)

        self.imgs_btn_layout.addLayout(self.imgs_layout)
        self.imgs_btn_layout.addLayout(self.btns_layout)

        self.total_layout.addLayout(self.imgs_btn_layout)
        self.total_layout.addLayout(self.paint_board_layout)

        # self.setLayout(self.total_layout)

        self.total_widget = QWidget()
        self.total_widget.setLayout(self.total_layout)

        self.setCentralWidget(self.total_widget)

        font = QtGui.QFont()
        # font.setFamily("Arial")  # 括号里可以设置成自己想要的其它字体
        font.setPointSize(20)  # 括号里的数字可以设置成自己想要的字体大小
        # self.total_widget.setFont(font)
        self.setFont(font)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    mainWindow = mattingWindow()
    mainWindow.show()


    sys.exit(app.exec())

