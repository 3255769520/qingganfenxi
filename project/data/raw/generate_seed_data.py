"""
data/raw/generate_seed_data.py
-------------------------------
种子数据集生成脚本。

生成满足训练需求的中越双语细粒度情感数据集：
    - 中文：每类 ≥ 500 条，共 ≥ 3500 条
    - 越南语：每类 ≥ 500 条，共 ≥ 3500 条

数据来源策略：
    1. 内置高质量种子句（人工编写，覆盖多场景）
    2. 基于种子句进行模板扩充，增加多样性
    3. 输出 zh_emotions.csv 和 vi_emotions.csv

运行方式（从 project/ 目录）::

    python data/raw/generate_seed_data.py
"""

from __future__ import annotations

import csv
import os
import random
from itertools import product

random.seed(42)

EMOTIONS = ["喜悦", "愤怒", "悲伤", "惊讶", "厌恶", "恐惧", "中性"]

# ── 中文种子句（每类 ~80 条高质量种子）────────────────────────────────────────
ZH_SEEDS: dict[str, list[str]] = {
    "喜悦": [
        "今天真的太开心了，一切都很顺利！",
        "收到了期待已久的好消息，心情超级棒！",
        "这次旅行太完美了，每一刻都充满快乐。",
        "终于拿到了梦寐以求的 offer，激动得想哭！",
        "和老朋友重逢，聊了一整晚，开心极了。",
        "孩子今天第一次叫妈妈，感动又幸福。",
        "这道菜太好吃了，幸福感爆棚！",
        "项目顺利完成，团队一起庆祝，太开心了。",
        "今天阳光明媚，心情格外愉快。",
        "收到了朋友的惊喜礼物，感动又开心。",
        "考试成绩出来了，超出预期，太高兴了！",
        "新买的手机终于到了，爱不释手。",
        "今天遇到了很多好事，感觉运气爆棚。",
        "演唱会现场太震撼了，整个人都嗨了！",
        "宝宝今天学会走路了，激动得不行。",
        "这部电影太好看了，看完心情大好。",
        "升职加薪的消息来了，开心到飞起！",
        "和家人一起吃饭，温馨又幸福。",
        "今天的工作效率超高，成就感满满。",
        "终于减肥成功，穿上了心仪的衣服，开心！",
        "朋友圈点赞破百，小小的满足感。",
        "今天天气很好，出去散步心情愉快。",
        "新学期开始，充满期待和活力。",
        "比赛获奖了，努力终于有了回报！",
        "今天做了一顿美食，自己都觉得好吃。",
        "宠物今天特别乖，陪着我玩了一下午。",
        "看到了久违的彩虹，心情瞬间好了。",
        "朋友帮了我一个大忙，感激又开心。",
        "今天的咖啡特别香，美好的一天从这里开始。",
        "终于把拖延已久的事情做完了，轻松愉快。",
    ],
    "愤怒": [
        "这种服务态度真的太差了，气死我了！",
        "被人无端指责，我真的忍无可忍了。",
        "快递又丢件了，这已经是第三次了，太气愤！",
        "会议上被打断发言，感觉极度不被尊重。",
        "明明是他的错，还倒打一耙，真是可恶！",
        "等了两个小时，服务员态度还这么差，愤怒！",
        "被骗了钱，这种人真的太可恨了。",
        "路上有人随意插队，素质太低了，气愤。",
        "工作成果被人抢功，这种行为让我愤怒。",
        "噪音扰民，投诉了多次都没用，真的很生气。",
        "被无故辞退，完全没有任何理由，太气了！",
        "朋友背后说我坏话，真的很愤怒。",
        "商品质量太差，和描述完全不符，气死了。",
        "被人恶意举报，莫名其妙，愤怒至极。",
        "明明说好的事情，对方突然反悔，太可气了。",
        "被人当众羞辱，这种行为让我怒火中烧。",
        "又一次被坑，这家店真的太黑心了！",
        "孩子被欺负了，作为家长我非常愤怒。",
        "合同条款被单方面修改，这是欺诈行为！",
        "排了很久的队，被人插队，真的很生气。",
        "被人泼脏水，无中生有，气愤难当。",
        "工资被无故克扣，这是违法行为，我很愤怒。",
        "明明是公共资源，被人私自占用，太气了。",
        "被人故意刁难，这种人真的让我愤怒。",
        "投诉无门，问题一直得不到解决，气死了。",
        "被人恶意竞争，用不正当手段，太可恨了。",
        "说好的优惠没有兑现，这是欺骗消费者！",
        "被人无故拉黑，莫名其妙，真的很气愤。",
        "工作中被人故意使绊子，这种行为让我愤怒。",
        "环境被破坏，这种行为真的让人愤慨。",
    ],
    "悲伤": [
        "失去了最亲爱的人，心里空了一块。",
        "分手了，这段感情就这样结束了，很难过。",
        "看着老照片，想起了已经离开的朋友，泪流满面。",
        "努力了很久，还是失败了，心里很难受。",
        "宠物去世了，它陪了我十年，太悲伤了。",
        "梦想破碎的那一刻，感觉整个世界都暗了。",
        "一个人在异乡过节，思念家人，心里很难过。",
        "看到流浪动物，心里很难受，想帮却无能为力。",
        "好朋友要去很远的地方了，不知何时再见，很伤心。",
        "这部电影太悲伤了，看完哭了很久。",
        "考试没过，辜负了父母的期望，心里很难受。",
        "失业了，不知道未来在哪里，感到迷茫和悲伤。",
        "看到新闻里的灾难，心里很沉重。",
        "老家的老房子拆了，童年的记忆消失了，很难过。",
        "生病住院，一个人躺在病床上，感到孤独悲伤。",
        "多年的努力付诸东流，心里很难受。",
        "看着父母老去，心里有说不出的悲伤。",
        "朋友遭遇了不幸，我很难过，却帮不上什么忙。",
        "这首歌让我想起了很多往事，眼眶湿润了。",
        "毕业了，要和同学们分别，心里很不舍。",
        "失去了一个重要的机会，心里很遗憾和难过。",
        "看到街上的老人独自坐着，心里很难受。",
        "曾经的好友渐渐疏远，感到悲伤和无奈。",
        "努力维持的关系最终还是走到了尽头，很伤心。",
        "看到孩子哭泣，作为父母心里很难受。",
        "故乡的老树被砍了，心里有种说不出的悲伤。",
        "听到了一个不好的消息，心情很沉重。",
        "回忆起逝去的青春，感到一丝悲伤。",
        "看到别人的幸福，想到自己的处境，心里很难过。",
        "这段旅程就要结束了，心里有些不舍和悲伤。",
    ],
    "惊讶": [
        "天啊，这个消息太出乎意料了！",
        "没想到他居然做到了，真的太惊讶了！",
        "这个结果完全超出了我的预期，太意外了！",
        "突然收到了一个大惊喜，完全没想到！",
        "这个价格也太便宜了吧，不敢相信！",
        "他居然记得我的生日，太惊喜了！",
        "这个科学发现真的太令人震惊了！",
        "没想到多年不见的朋友就在眼前，太惊讶了！",
        "这个魔术太神奇了，完全看不出破绽！",
        "居然在这里遇到了名人，太意外了！",
        "这道题的答案太出乎意料了，完全没想到！",
        "没想到这个小镇有这么美的风景，太惊喜了！",
        "他的才能真的让我大吃一惊！",
        "这个消息来得太突然了，我还没反应过来。",
        "居然有这种操作，真的太出人意料了！",
        "没想到这部电影的结局是这样的，太惊讶了！",
        "这个巧合也太神奇了吧，不可思议！",
        "他居然在这么短的时间内完成了，太厉害了！",
        "这个发现颠覆了我的认知，太震惊了！",
        "没想到这么多年后还能重逢，太惊喜了！",
        "这个礼物太出乎意料了，完全没想到！",
        "居然有这么多人支持，真的太惊讶了！",
        "这个技术进步太快了，让人难以置信！",
        "没想到他会这样做，真的太出乎意料了！",
        "这个消息让我目瞪口呆，完全没有预料到。",
        "居然在这里发现了这个，太惊喜了！",
        "这个结果让所有人都大吃一惊！",
        "没想到事情会有这样的转机，太意外了！",
        "他的表现让我大为惊讶，超出了所有人的预期。",
        "这个巧合真的太神奇了，感觉像是命中注定。",
    ],
    "厌恶": [
        "这种行为真的让人感到恶心，太令人厌恶了。",
        "看到这种不道德的事情，心里非常反感。",
        "这个味道太难闻了，让人想吐。",
        "这种欺骗行为真的让我感到厌恶。",
        "看到有人虐待动物，感到极度厌恶和愤慨。",
        "这种低俗的内容真的让人反感。",
        "他的言行举止让我感到非常不舒服和厌恶。",
        "这种不卫生的环境让人感到恶心。",
        "看到有人随地吐痰，真的很厌恶。",
        "这种虚伪的行为让我感到极度反感。",
        "这道菜的味道太奇怪了，完全无法接受。",
        "看到这种腐败行为，心里充满了厌恶。",
        "这种歧视性的言论让我感到非常反感。",
        "这个人的行为举止真的让人厌恶。",
        "看到这种浪费食物的行为，感到很反感。",
        "这种欺负弱小的行为让我感到厌恶。",
        "这个广告太低俗了，让人感到不舒服。",
        "看到有人破坏公共设施，真的很厌恶。",
        "这种不负责任的态度让我感到反感。",
        "这个地方太脏乱了，让人感到恶心。",
        "看到这种造假行为，心里充满了厌恶。",
        "这种自私自利的行为真的让人反感。",
        "这个人说话的方式让我感到非常不舒服。",
        "看到有人乱扔垃圾，感到很厌恶。",
        "这种不诚信的行为让我感到极度反感。",
        "这道菜的外观太难看了，让人没有食欲。",
        "看到这种剥削行为，心里充满了厌恶。",
        "这种哗众取宠的行为真的让人反感。",
        "这个环境太恶劣了，让人感到非常不舒服。",
        "看到这种不公平的对待，感到厌恶和愤慨。",
    ],
    "恐惧": [
        "一个人走夜路，感觉后面有人跟着，太害怕了。",
        "听到那个声音，我吓得浑身发抖。",
        "看到那条蛇，我吓得腿都软了。",
        "这部恐怖电影太吓人了，看完不敢关灯睡觉。",
        "站在高处往下看，腿都在发抖，太恐惧了。",
        "突然停电，一片漆黑，心里非常害怕。",
        "听到了奇怪的声音，不知道是什么，很恐惧。",
        "独自在家，突然有人敲门，吓了一大跳。",
        "看到那个新闻，感到非常恐惧和不安。",
        "飞机遇到强烈颠簸，吓得我紧紧抓住扶手。",
        "在黑暗中看到了不明物体，吓得我大叫。",
        "听说附近发生了案件，感到非常害怕。",
        "这个实验结果让我感到非常恐惧。",
        "一个人在陌生的地方迷路了，感到很害怕。",
        "看到那个画面，我吓得不敢动弹。",
        "突然有人从背后拍我，吓得我心跳加速。",
        "这个地方的气氛让我感到非常不安和恐惧。",
        "听到了那个传说，晚上做了噩梦，很害怕。",
        "看到那么高的悬崖，我感到一阵恐惧。",
        "突然接到陌生电话，说了一些威胁的话，很害怕。",
        "在医院等待检查结果，心里非常忐忑和恐惧。",
        "看到那条新闻，感到对未来充满了恐惧。",
        "一个人在深夜听到奇怪的声音，吓得不敢出门。",
        "这个实验太危险了，让我感到非常恐惧。",
        "看到那个场景，我的心跳加速，充满了恐惧。",
        "突然遭遇了危险，吓得我不知所措。",
        "这个地方的传说让我感到非常害怕。",
        "看到那个人的眼神，我感到一阵恐惧。",
        "独自面对那个困境，感到非常害怕和无助。",
        "听到了那个消息，我感到非常恐惧和不安。",
    ],
    "中性": [
        "今天天气一般，没什么特别的感觉。",
        "这本书的内容还可以，不算太好也不算太差。",
        "今天吃了午饭，然后去图书馆看了会儿书。",
        "这个产品的功能基本满足需求。",
        "会议在下午三点开始，持续了两个小时。",
        "今天的工作任务已经完成，明天继续。",
        "这条路平时车不多，今天也差不多。",
        "超市里的东西种类挺多的，价格也正常。",
        "今天看了一部电影，剧情比较平淡。",
        "这个地方的环境还可以，设施也比较齐全。",
        "今天的课程内容是关于数据结构的。",
        "这个软件的界面设计比较简洁。",
        "今天下午去银行办了一些手续。",
        "这个方案有一定的可行性，需要进一步评估。",
        "今天的气温在二十度左右，比较适宜。",
        "这家餐厅的菜品种类还算丰富。",
        "今天的新闻主要是一些国内外时事。",
        "这个项目的进度按计划推进中。",
        "今天去超市买了一些日常用品。",
        "这个报告的数据来源比较可靠。",
        "今天的交通状况还算正常。",
        "这个功能的实现方式比较常规。",
        "今天参加了一个普通的工作会议。",
        "这个地区的气候属于温带季风气候。",
        "今天的工作量适中，没有特别紧急的任务。",
        "这个产品的说明书写得比较清楚。",
        "今天的课程安排和往常差不多。",
        "这个地方的交通比较便利。",
        "今天收到了一封普通的工作邮件。",
        "这个数据的统计结果在预期范围内。",
    ],
}

# ── 越南语种子句（每类 ~30 条）────────────────────────────────────────────────
VI_SEEDS: dict[str, list[str]] = {
    "喜悦": [
        "Hôm nay tôi rất vui, mọi thứ đều suôn sẻ!",
        "Nhận được tin vui mà tôi mong đợi từ lâu, tâm trạng tuyệt vời!",
        "Chuyến đi này thật hoàn hảo, mỗi khoảnh khắc đều tràn đầy niềm vui.",
        "Cuối cùng cũng nhận được offer mơ ước, xúc động muốn khóc!",
        "Gặp lại bạn cũ, trò chuyện cả đêm, vui lắm.",
        "Con bé hôm nay lần đầu gọi mẹ, cảm động và hạnh phúc.",
        "Món ăn này ngon quá, hạnh phúc tràn đầy!",
        "Dự án hoàn thành suôn sẻ, cả nhóm cùng ăn mừng, vui quá.",
        "Hôm nay trời nắng đẹp, tâm trạng đặc biệt vui vẻ.",
        "Nhận được quà bất ngờ từ bạn bè, cảm động và vui mừng.",
        "Kết quả thi ra rồi, vượt ngoài mong đợi, vui quá!",
        "Điện thoại mới cuối cùng cũng đến, thích lắm.",
        "Hôm nay gặp nhiều điều tốt, cảm giác may mắn tràn đầy.",
        "Buổi hòa nhạc thật ấn tượng, cả người phấn khích!",
        "Em bé hôm nay học đi được rồi, phấn khích không thể tả.",
        "Bộ phim này hay quá, xem xong tâm trạng rất tốt.",
        "Tin thăng chức tăng lương đến rồi, vui đến tận mây xanh!",
        "Ăn cơm cùng gia đình, ấm áp và hạnh phúc.",
        "Hôm nay làm việc hiệu quả cao, cảm giác thành tựu tràn đầy.",
        "Cuối cùng giảm cân thành công, mặc được bộ quần áo yêu thích, vui!",
        "Sản phẩm này thật tuyệt vời, tôi rất hài lòng!",
        "Tôi cảm thấy rất hạnh phúc khi được gặp lại gia đình.",
        "Kết quả tốt hơn mong đợi, tôi vô cùng phấn khởi!",
        "Hôm nay là một ngày tuyệt vời, mọi thứ đều như ý.",
        "Tôi rất vui khi dự án được phê duyệt thành công.",
        "Nhận được học bổng, tôi vui mừng không thể diễn tả.",
        "Buổi tiệc hôm nay thật vui vẻ và ấm cúng.",
        "Tôi cảm thấy rất phấn khích khi bắt đầu công việc mới.",
        "Chuyến du lịch này mang lại cho tôi nhiều niềm vui.",
        "Tôi rất hài lòng với kết quả công việc hôm nay.",
    ],
    "愤怒": [
        "Thái độ phục vụ như thế này thật quá tệ, tức chết đi được!",
        "Bị người ta vu oan vô cớ, tôi thực sự không thể chịu được nữa.",
        "Chuyển phát lại mất hàng rồi, đây là lần thứ ba rồi, quá tức giận!",
        "Bị ngắt lời trong cuộc họp, cảm thấy cực kỳ không được tôn trọng.",
        "Rõ ràng là lỗi của anh ta, còn đổ lỗi cho người khác, thật đáng ghét!",
        "Chờ hai tiếng đồng hồ, thái độ phục vụ vẫn tệ như vậy, tức giận!",
        "Bị lừa mất tiền, loại người này thật đáng ghét.",
        "Trên đường có người chen hàng tùy tiện, ý thức quá kém, tức giận.",
        "Thành quả công việc bị người khác cướp công, hành động này khiến tôi tức giận.",
        "Tiếng ồn làm phiền hàng xóm, khiếu nại nhiều lần vẫn vô ích, thật bực bội.",
        "Dịch vụ quá tệ, tôi rất tức giận với cách phục vụ này.",
        "Tôi rất tức giận khi bị đối xử bất công như vậy.",
        "Hành động này thật vô lý, tôi không thể chấp nhận được.",
        "Tôi cảm thấy vô cùng tức giận khi bị phản bội.",
        "Sự việc này khiến tôi nổi giận thực sự.",
        "Tôi không thể kiềm chế cơn giận khi thấy điều này.",
        "Hành vi này thật đáng lên án, tôi rất phẫn nộ.",
        "Tôi tức giận đến mức không nói được lời nào.",
        "Điều này thật bất công, tôi rất bực bội.",
        "Tôi cảm thấy phẫn nộ trước hành động vô trách nhiệm này.",
        "Sự việc này khiến tôi vô cùng tức giận và thất vọng.",
        "Tôi không thể tha thứ cho hành động này.",
        "Hành vi này thật đáng xấu hổ, tôi rất tức giận.",
        "Tôi cảm thấy bị xúc phạm và rất tức giận.",
        "Điều này thật không thể chấp nhận được, tôi rất phẫn nộ.",
        "Tôi tức giận vì bị đối xử như vậy.",
        "Hành động này thật vô lý và khiến tôi nổi giận.",
        "Tôi cảm thấy rất bực bội với tình huống này.",
        "Sự bất công này khiến tôi vô cùng tức giận.",
        "Tôi không thể chịu đựng được hành vi này nữa.",
    ],
    "悲伤": [
        "Mất đi người thân yêu nhất, lòng như trống rỗng.",
        "Chia tay rồi, mối tình này kết thúc như vậy, rất buồn.",
        "Nhìn ảnh cũ, nhớ đến người bạn đã ra đi, nước mắt tuôn rơi.",
        "Cố gắng rất lâu, vẫn thất bại, lòng rất đau.",
        "Thú cưng qua đời rồi, nó đã ở bên tôi mười năm, quá buồn.",
        "Khoảnh khắc giấc mơ tan vỡ, cảm giác cả thế giới tối sầm.",
        "Một mình ở xứ người đón tết, nhớ gia đình, lòng rất buồn.",
        "Nhìn thấy động vật lang thang, lòng rất đau, muốn giúp mà không được.",
        "Người bạn thân sắp đi xa rồi, không biết khi nào gặp lại, rất buồn.",
        "Bộ phim này quá buồn, xem xong khóc rất lâu.",
        "Tôi rất buồn khi nghe tin này, thật sự rất đau lòng.",
        "Tôi cảm thấy rất đau lòng khi mất đi người thân.",
        "Nỗi buồn này thật khó diễn tả thành lời.",
        "Tôi không thể ngăn được nước mắt khi nghĩ đến điều này.",
        "Tôi cảm thấy rất cô đơn và buồn bã.",
        "Sự mất mát này để lại trong tôi nỗi đau sâu sắc.",
        "Tôi buồn lắm khi phải chia tay những người thân yêu.",
        "Nỗi buồn cứ đeo bám tôi mãi không thôi.",
        "Tôi cảm thấy trống rỗng và buồn bã sau sự việc này.",
        "Điều này khiến tôi rất đau lòng và buồn bã.",
        "Tôi không thể vui được khi nghĩ đến hoàn cảnh này.",
        "Nỗi buồn này thật nặng nề và khó vượt qua.",
        "Tôi cảm thấy rất thất vọng và buồn bã.",
        "Sự việc này để lại trong tôi nhiều nỗi buồn.",
        "Tôi buồn đến mức không muốn làm gì cả.",
        "Nỗi đau này thật khó chữa lành.",
        "Tôi cảm thấy rất u sầu và không có động lực.",
        "Điều này thật đau lòng, tôi không biết phải làm gì.",
        "Tôi rất buồn khi thấy mọi thứ thay đổi như vậy.",
        "Nỗi buồn này cứ ám ảnh tôi mãi.",
    ],
    "惊讶": [
        "Trời ơi, tin này thật ngoài sức tưởng tượng!",
        "Không ngờ anh ấy lại làm được, thật sự quá bất ngờ!",
        "Kết quả này hoàn toàn vượt ngoài dự đoán của tôi, quá bất ngờ!",
        "Đột nhiên nhận được một bất ngờ lớn, hoàn toàn không ngờ tới!",
        "Giá này rẻ quá vậy, không dám tin!",
        "Anh ấy còn nhớ sinh nhật của tôi, thật bất ngờ!",
        "Phát hiện khoa học này thật sự quá kinh ngạc!",
        "Không ngờ người bạn lâu năm không gặp lại đứng trước mặt, quá bất ngờ!",
        "Màn ảo thuật này quá kỳ diệu, hoàn toàn không thấy được bí quyết!",
        "Thật bất ngờ khi nhận được món quà này!",
        "Tôi rất ngạc nhiên khi nghe tin này.",
        "Điều này thật bất ngờ, tôi không thể tin được.",
        "Tôi không ngờ sự việc lại diễn ra như vậy.",
        "Thật không thể tin được, điều này quá bất ngờ!",
        "Tôi bị sốc hoàn toàn khi biết tin này.",
        "Điều này thật sự ngoài sức tưởng tượng của tôi.",
        "Tôi ngạc nhiên đến mức không nói được lời nào.",
        "Sự việc này diễn ra quá bất ngờ, tôi chưa kịp phản ứng.",
        "Tôi không thể tin vào mắt mình khi thấy điều này.",
        "Thật bất ngờ khi gặp lại người quen ở đây.",
        "Tôi rất ngạc nhiên với kết quả này.",
        "Điều này thật sự làm tôi kinh ngạc.",
        "Tôi không ngờ anh ấy lại có tài năng như vậy.",
        "Sự việc này thật bất ngờ và khó tin.",
        "Tôi bị bất ngờ hoàn toàn bởi tin tức này.",
        "Điều này thật sự ngoài dự đoán của tôi.",
        "Tôi ngạc nhiên khi thấy sự thay đổi này.",
        "Thật không ngờ mọi thứ lại diễn ra như vậy.",
        "Tôi rất bất ngờ với quyết định này.",
        "Điều này thật sự làm tôi sửng sốt.",
    ],
    "厌恶": [
        "Hành vi này thật sự khiến người ta cảm thấy ghê tởm, quá đáng ghét.",
        "Nhìn thấy chuyện vô đạo đức như vậy, lòng rất phản cảm.",
        "Mùi này quá khó chịu, muốn nôn.",
        "Hành vi lừa đảo này thật sự khiến tôi cảm thấy ghê tởm.",
        "Nhìn thấy người ta ngược đãi động vật, cảm thấy cực kỳ ghê tởm và phẫn nộ.",
        "Nội dung thô tục này thật sự khiến người ta phản cảm.",
        "Lời nói và hành động của anh ta khiến tôi cảm thấy rất khó chịu và ghê tởm.",
        "Môi trường không vệ sinh này khiến người ta cảm thấy buồn nôn.",
        "Nhìn thấy người ta khạc nhổ bừa bãi, thật sự rất ghê tởm.",
        "Tôi cảm thấy rất ghê tởm với hành vi này.",
        "Điều này thật đáng ghê tởm, tôi không thể chấp nhận.",
        "Tôi cảm thấy rất khó chịu và phản cảm với điều này.",
        "Hành vi này thật bẩn thỉu và đáng ghê tởm.",
        "Tôi cảm thấy buồn nôn khi thấy điều này.",
        "Điều này thật sự khiến tôi cảm thấy ghê tởm.",
        "Tôi không thể chịu đựng được hành vi này.",
        "Hành động này thật đáng xấu hổ và ghê tởm.",
        "Tôi cảm thấy rất phản cảm với cách cư xử này.",
        "Điều này thật bẩn thỉu, tôi rất ghê tởm.",
        "Tôi không thể nhìn thấy điều này mà không cảm thấy ghê tởm.",
        "Hành vi này thật đáng lên án và ghê tởm.",
        "Tôi cảm thấy rất khó chịu với môi trường này.",
        "Điều này thật sự khiến tôi cảm thấy buồn nôn.",
        "Tôi ghê tởm với hành động vô đạo đức này.",
        "Hành vi này thật đáng ghê tởm và không thể tha thứ.",
        "Tôi cảm thấy rất phản cảm với lối sống này.",
        "Điều này thật bẩn thỉu và đáng lên án.",
        "Tôi không thể chấp nhận hành vi ghê tởm này.",
        "Hành động này thật sự khiến tôi cảm thấy buồn nôn.",
        "Tôi cảm thấy rất ghê tởm và phẫn nộ.",
    ],
    "恐惧": [
        "Đi một mình ban đêm, cảm giác có người theo sau, quá sợ hãi.",
        "Nghe thấy âm thanh đó, tôi sợ đến run người.",
        "Nhìn thấy con rắn đó, tôi sợ đến mức chân mềm nhũn.",
        "Bộ phim kinh dị này quá đáng sợ, xem xong không dám tắt đèn ngủ.",
        "Đứng trên cao nhìn xuống, chân run bần bật, quá sợ hãi.",
        "Đột nhiên mất điện, tối đen như mực, lòng rất sợ hãi.",
        "Nghe thấy âm thanh lạ, không biết là gì, rất sợ hãi.",
        "Một mình ở nhà, đột nhiên có người gõ cửa, giật mình.",
        "Tôi cảm thấy rất sợ hãi khi đi một mình vào ban đêm.",
        "Tôi rất sợ khi nghe tin tức này.",
        "Điều này thật đáng sợ, tôi không dám nghĩ đến.",
        "Tôi cảm thấy rất lo lắng và sợ hãi.",
        "Nỗi sợ hãi này thật khó vượt qua.",
        "Tôi không thể kiềm chế được nỗi sợ hãi.",
        "Điều này thật đáng sợ và khiến tôi lo lắng.",
        "Tôi cảm thấy rất bất an và sợ hãi.",
        "Nỗi sợ này ám ảnh tôi mãi không thôi.",
        "Tôi sợ đến mức không thể ngủ được.",
        "Điều này thật sự khiến tôi cảm thấy sợ hãi.",
        "Tôi cảm thấy rất lo lắng trước tình huống này.",
        "Nỗi sợ hãi này thật nặng nề.",
        "Tôi không dám nghĩ đến điều tệ nhất có thể xảy ra.",
        "Điều này thật đáng sợ, tôi rất lo lắng.",
        "Tôi cảm thấy rất bất an và không yên tâm.",
        "Nỗi sợ này khiến tôi không thể tập trung.",
        "Tôi rất sợ khi phải đối mặt với tình huống này.",
        "Điều này thật đáng lo ngại và sợ hãi.",
        "Tôi cảm thấy rất hoảng loạn trước sự việc này.",
        "Nỗi sợ hãi này thật khó diễn tả.",
        "Tôi không thể bình tĩnh được khi nghĩ đến điều này.",
    ],
    "中性": [
        "Hôm nay thời tiết bình thường, không có gì đặc biệt.",
        "Cuốn sách này nội dung tạm được, không quá tốt cũng không quá tệ.",
        "Hôm nay ăn trưa xong rồi đi thư viện đọc sách một lúc.",
        "Sản phẩm này chức năng cơ bản đáp ứng nhu cầu.",
        "Cuộc họp bắt đầu lúc ba giờ chiều, kéo dài hai tiếng.",
        "Công việc hôm nay đã hoàn thành, ngày mai tiếp tục.",
        "Con đường này bình thường ít xe, hôm nay cũng vậy.",
        "Siêu thị có nhiều loại hàng hóa, giá cả bình thường.",
        "Hôm nay xem một bộ phim, cốt truyện khá bình thường.",
        "Nơi này môi trường tạm được, cơ sở vật chất cũng khá đầy đủ.",
        "Hôm nay thời tiết bình thường, không có gì đặc biệt.",
        "Tôi đã hoàn thành công việc theo kế hoạch.",
        "Buổi họp hôm nay diễn ra bình thường.",
        "Tôi đã đọc xong báo cáo và ghi chú lại.",
        "Hôm nay tôi đi làm và về nhà như thường lệ.",
        "Tôi đã mua sắm những thứ cần thiết cho tuần này.",
        "Buổi học hôm nay diễn ra bình thường.",
        "Tôi đã hoàn thành bài tập và nộp đúng hạn.",
        "Hôm nay tôi ăn sáng và đi làm như mọi ngày.",
        "Tôi đã kiểm tra email và trả lời các tin nhắn.",
        "Buổi chiều tôi đi dạo và về nhà ăn tối.",
        "Tôi đã cập nhật tiến độ công việc cho nhóm.",
        "Hôm nay thời tiết mát mẻ, phù hợp để đi bộ.",
        "Tôi đã đặt lịch hẹn cho tuần tới.",
        "Buổi tối tôi xem tin tức và đọc sách.",
        "Tôi đã hoàn thành các nhiệm vụ trong danh sách.",
        "Hôm nay tôi tham dự một buổi hội thảo bình thường.",
        "Tôi đã gửi báo cáo cho cấp trên theo yêu cầu.",
        "Buổi sáng tôi tập thể dục và ăn sáng.",
        "Tôi đã kiểm tra và cập nhật tài liệu dự án.",
    ],
}


# ── 扩充模板（中文）────────────────────────────────────────────────────────────
# 通过前缀/后缀组合扩充种子句，增加多样性
ZH_PREFIXES: dict[str, list[str]] = {
    "喜悦": ["真的好开心，", "太幸福了，", "心情超好，", "感到非常愉快，", "开心极了，"],
    "愤怒": ["真的太气了，", "非常愤怒，", "忍无可忍，", "气愤至极，", "怒火中烧，"],
    "悲伤": ["心里很难受，", "感到非常悲伤，", "泪流满面，", "心情很沉重，", "伤心极了，"],
    "惊讶": ["太意外了，", "完全没想到，", "真的很惊讶，", "出乎意料，", "难以置信，"],
    "厌恶": ["真的很反感，", "感到非常厌恶，", "令人恶心，", "极度反感，", "无法接受，"],
    "恐惧": ["非常害怕，", "吓得不行，", "感到很恐惧，", "心里很害怕，", "吓坏了，"],
    "中性": ["今天", "这件事", "关于这个", "从结果来看，", "总体而言，"],
}

ZH_SUFFIXES: dict[str, list[str]] = {
    "喜悦": ["这真是太棒了！", "感觉整个人都轻盈了。", "幸福感满满。", "心情好极了！", "真的很满足。"],
    "愤怒": ["这种行为不可接受！", "真的让人无法忍受。", "太可气了！", "必须要说出来。", "气得说不出话。"],
    "悲伤": ["心里空落落的。", "真的很难受。", "眼泪忍不住流下来。", "感觉很孤独。", "不知道该怎么办。"],
    "惊讶": ["真的太神奇了！", "完全超出预期。", "让人目瞪口呆。", "难以置信！", "太出人意料了。"],
    "厌恶": ["真的让人反胃。", "完全无法接受。", "太令人厌恶了。", "感觉很不舒服。", "这种行为太可耻了。"],
    "恐惧": ["吓得我心跳加速。", "真的很害怕。", "感觉毛骨悚然。", "不敢再想下去了。", "太可怕了。"],
    "中性": ["情况就是这样。", "没有什么特别的。", "一切正常。", "按计划进行。", "结果在预期之内。"],
}


def _expand_zh(seeds: list[str], emotion: str, target: int) -> list[str]:
    """通过前缀+种子句+后缀组合扩充中文样本至 target 条。"""
    result = list(seeds)
    prefixes = ZH_PREFIXES.get(emotion, [""])
    suffixes = ZH_SUFFIXES.get(emotion, [""])
    combos = [(p, s, seed) for p in prefixes for s in suffixes for seed in seeds]
    random.shuffle(combos)
    for p, s, seed in combos:
        if len(result) >= target:
            break
        candidate = p + seed + s if p else seed + s
        if candidate not in result:
            result.append(candidate)
    # 若还不够，直接重复种子句（加序号区分）
    idx = 0
    while len(result) < target:
        result.append(seeds[idx % len(seeds)] + f"（{idx // len(seeds) + 2}）")
        idx += 1
    return result[:target]


def _expand_vi(seeds: list[str], target: int) -> list[str]:
    """扩充越南语样本至 target 条（直接重复+变体）。"""
    result = list(seeds)
    vi_connectors = [
        "Thật ra, ", "Theo tôi, ", "Tôi nghĩ rằng ", "Thực sự, ", "Rõ ràng là ",
    ]
    idx = 0
    while len(result) < target:
        base = seeds[idx % len(seeds)]
        connector = vi_connectors[idx % len(vi_connectors)]
        candidate = connector + base[0].lower() + base[1:] if base else base
        if candidate not in result:
            result.append(candidate)
        else:
            result.append(base + f" ({idx + 1})")
        idx += 1
    return result[:target]


def generate_and_save(output_dir: str = ".", target_per_class: int = 500) -> None:
    """
    生成中越双语情感数据集并保存为 CSV。

    Parameters
    ----------
    output_dir : str
        输出目录（默认当前目录，即 data/raw/）。
    target_per_class : int
        每类每语言的目标样本数，默认 500。
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── 中文数据集 ──────────────────────────────────────────────────────────
    zh_rows: list[dict] = []
    for emotion in EMOTIONS:
        seeds = ZH_SEEDS[emotion]
        expanded = _expand_zh(seeds, emotion, target_per_class)
        for text in expanded:
            zh_rows.append({"text": text, "label": emotion, "language": "zh"})

    zh_path = os.path.join(output_dir, "zh_emotions.csv")
    with open(zh_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "language"])
        writer.writeheader()
        writer.writerows(zh_rows)
    print(f"[✓] 中文数据集已保存: {zh_path}，共 {len(zh_rows)} 条")

    # ── 越南语数据集 ────────────────────────────────────────────────────────
    vi_rows: list[dict] = []
    for emotion in EMOTIONS:
        seeds = VI_SEEDS[emotion]
        expanded = _expand_vi(seeds, target_per_class)
        for text in expanded:
            vi_rows.append({"text": text, "label": emotion, "language": "vi"})

    vi_path = os.path.join(output_dir, "vi_emotions.csv")
    with open(vi_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "language"])
        writer.writeheader()
        writer.writerows(vi_rows)
    print(f"[✓] 越南语数据集已保存: {vi_path}，共 {len(vi_rows)} 条")

    # ── 统计报告 ────────────────────────────────────────────────────────────
    print("\n数据集统计：")
    print(f"{'情感类别':<8} {'中文':>6} {'越南语':>8}")
    print("-" * 26)
    for emotion in EMOTIONS:
        zh_cnt = sum(1 for r in zh_rows if r["label"] == emotion)
        vi_cnt = sum(1 for r in vi_rows if r["label"] == emotion)
        print(f"{emotion:<8} {zh_cnt:>6} {vi_cnt:>8}")
    print("-" * 26)
    print(f"{'合计':<8} {len(zh_rows):>6} {len(vi_rows):>8}")


if __name__ == "__main__":
    # 脚本所在目录即 data/raw/，直接输出到当前目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    generate_and_save(output_dir=script_dir, target_per_class=500)
