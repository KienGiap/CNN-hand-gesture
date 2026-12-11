# Tạo 1 class sinh viên gồm các thuộc tính: Tên, mã sinh viên, điểm thực tập, điểm đồ án.
# Phương thức tính điểm TB = (7*điểm thực tâp + 8*điểm đồ án)/15
# - Nhập 1 list gồm n sinh viên
# - In danh sách sinh viên vừa nhập
# - Sắp xếp danh sách sinh viên theo thứ tự giảm dần của điểm TB
# - Xóa tên các sinh viên có điểm TB < 4.0


class SinhVien:
	tensv = None
	msv = None
	diemtt = None
	doan = None
	def trungbinh(self):
		return (7*self.diemtt + 8 * self.doan)/15
	def prds(self):
		print("ten: ",self.tensv,"msv: ",self.msv,"diemtt: ",self.diemtt,"doan: ",self.doan)
	def __init__(self,ten,msv,tt,doan):
		self.tensv = ten
		self.msv = msv
		self.diemtt = tt
		self.doan = doan

ds = []
def NhapInput(ds):
	i = 1
	n = 0
	while( n <= 0 ):
		try:
			n = int(input("nhap n:"))
		except:
			print("nhap lai n")

	while(True):
		print("sv: ",i)
		try:
			ten = input("ten ")
			msv = input("msv ")
			diemtt = float(input("diem tt "))
			doan = float(input("diem doan "))
			if diemtt >= 0 and diemtt <= 10:
				if doan >= 0 and doan <= 10:
					ds.append(SinhVien(ten,msv,diemtt,doan))
					i += 1
		except:
			print("nhap lai")
		if (i > n): return
mydict = {}

def main():
	mydict
	# NhapInput(ds)
	ds.append(SinhVien("ten1","msv1",5,6))
	ds.append(SinhVien("ten12","msv2",8,3))
	ds.append(SinhVien("ten3","msv3",3,2))

	for x in ds:
		x.prds()
	ds.sort(key=lambda x: x.trungbinh())
	print("=======sau khi sx giam dan diem tb")
	for x in ds:
		x.prds()
		if x.trungbinh() < 4.0:
			ds.remove(x)
	print("======sau khi xoa ten sinh vien")
	for x in ds:
		x.prds()

if __name__ == "__main__":
    main()